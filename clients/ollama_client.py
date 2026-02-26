# clients/ollama_client.py

import logging
import json
import re
import requests
from typing import Dict, List, Any, Optional

from Config_And_Entry.llm_interface import LLMInterface


class OllamaClient(LLMInterface):
    """
    LLM client implementation for Ollama (local server with models like LLaMA, Mistral, etc.).
    Implements the full LLMInterface contract for compatibility with RAG pipelines.
    """

# ====================================
# region 🔧 Initialization
# ====================================
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger("tesla_rag.llm.ollama")
        self.base_url = config.ollama_url
        self.model = getattr(config, "ollama_model", None) or config.llm_model
        self.timeout = int(getattr(config, "llm_http_timeout", 60))
# endregion


# ====================================
# region ✍️ Core Generation
# ====================================
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        General-purpose text generation using Ollama. Supports optional system prompt.
        """
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "options": {
                    "temperature": temperature or self.config.default_temperature,
                    "num_predict": max_tokens or self.config.default_max_tokens
                },
                "stream": False,
            }

            if system_prompt:
                payload["system"] = system_prompt

            response = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)
            response.raise_for_status()
            result = response.json()

            return {
                "text": result.get("response", ""),
                "model": self.model,
                "prompt": prompt,
                "tokens_used": {
                    "prompt": result.get("prompt_eval_count", 0),
                    "completion": result.get("eval_count", 0),
                    "total": result.get("prompt_eval_count", 0) + result.get("eval_count", 0),
                },
            }

        except Exception as e:
            self.logger.error(f"[generate] Failed: {e}")
            return {
                "text": "",
                "error": str(e),
                "model": self.model,
                "prompt": prompt
            }

    def simple_completion(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> Dict[str, Any]:
        """
        Simple generation without system prompt. Used in quick responses or classification.
        """
        return self.generate(prompt=prompt, temperature=temperature, max_tokens=max_tokens)
# endregion


# ====================================
# region 📚 Context-Aware Question Answering
# ====================================
    def answer_with_context(self, query: str, context: List[str]) -> Dict[str, Any]:
        """
        Combines query and RAG context into a single prompt, then generates an answer.
        """
        system_prompt = self.config.get_system_prompts().get("query_response")
        formatted_context = "\n\n---\n\n".join([f"Context {i + 1}:\n{c}" for i, c in enumerate(context)])
        prompt = f"Question: {query}\n\nContext:\n{formatted_context}"
        return self.generate(prompt=prompt, system_prompt=system_prompt)
# endregion


# ====================================
# region 📊 Financial Analysis & Extraction
# ====================================
    def complete_financial_analysis(self, text: str) -> Dict[str, Any]:
        """
        Performs a financial reasoning task (summary, risks, opportunities...).
        """
        system_prompt = self.config.get_system_prompts().get("financial_analysis")
        prompt = f"Analyze the following financial information from Tesla:\n\n{text}"
        return self.generate(prompt=prompt, system_prompt=system_prompt)

    def extract_structured_data(self, text: str) -> Dict[str, Any]:
        """
        Extracts structured data (JSON) from a financial paragraph.
        """
        system_prompt = self.config.get_system_prompts().get("data_extraction")
        prompt = f"Extract the financial data from the following text:\n\n{text}"
        result = self.generate(prompt=prompt, system_prompt=system_prompt)

        try:
            json_match = self._extract_json_from_text(result.get("text", ""))
            if json_match:
                result["parsed_data"] = json.loads(json_match)
            else:
                result["parsed_data"] = None
                result["parse_error"] = "No JSON found in response"
        except json.JSONDecodeError as e:
            result["parsed_data"] = None
            result["parse_error"] = f"JSON decode error: {e}"
        return result
# endregion


# ====================================
# region 📌 Reranking
# ====================================
    def rerank(self, query: str, documents: List[str]) -> List[Dict[str, Any]]:
        """
        Ranks documents based on their relevance to the query using an LLM.
        """
        system_prompt = (
            "You are a financial document expert.\n"
            f"Rank the following excerpts for the query: \"{query}\"\n"
            "Respond ONLY with JSON: [{\"index\": int, \"score\": float}]"
        )

        formatted_docs = "\n\n".join([f"Document {i}:\n{doc}" for i, doc in enumerate(documents)])
        prompt = f"{formatted_docs}\n\nRank the documents."

        result = self.generate(prompt=prompt, system_prompt=system_prompt)

        try:
            extracted_json = self._extract_json_from_text(result.get("text", ""))
            if not extracted_json:
                raise ValueError("No JSON found in response")
            ranks = json.loads(extracted_json)

            return [
                {"text": documents[r["index"]], "score": r["score"]}
                for r in sorted(ranks, key=lambda x: x["score"], reverse=True)
            ]
        except Exception as e:
            self.logger.error(f"[rerank] Failed to parse JSON: {e}")
            return [{"text": doc, "score": 0.0} for doc in documents]
# endregion


# ====================================
# region 🖼️ Vision (Unsupported)
# ====================================
    def analyze_slide_with_vision(self, image_path: str) -> Dict[str, Any]:
        """
        This client does not support vision tasks.
        """
        return {
            "error": "Vision not supported in OllamaClient.",
            "slide_path": image_path
        }
    
    def vision_extract_text(
        self,
        image: str,
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        This method is required by the LLMInterface but is not supported in Ollama.
        """
        return {"error": "Vision not supported in OllamaClient."}


# endregion

# ====================================
# region 🔍TODO Model Introspection (Optional)
# ====================================
# get_model_info(), get_token_usage(), etc.
# endregion

# ====================================
# region 📟 Model Information
# ====================================
    def get_model_info(self) -> Dict[str, Any]:
        """
        Returns metadata about the currently loaded Ollama model.
        """
        try:
            response = requests.get(f"{self.base_url}/api/show?name={self.model}", timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            self.logger.error(f"[get_model_info] Failed: {e}")
            return {"error": str(e)}
# endregion


# ====================================
# region 🧰 Utilities
# ====================================
    def _extract_json_from_text(self, text: str) -> Optional[str]:
        """
        Attempts to extract JSON (array or object) from a text blob.
        """
        array_match = re.search(r"\[\s*{.*?}\s*\]", text, re.DOTALL)
        if array_match:
            return array_match.group(0)

        object_match = re.search(r"{(?:[^{}]|{(?:[^{}]|{[^{}]*})*})*}", text, re.DOTALL)
        if object_match:
            return object_match.group(0)

        return None
# endregion

# ====================================
# region 🧰 Internal Helpers
# ====================================
# _extract_json_from_text(), _format_prompt(), etc.
# endregion

# clients/cohere_client.py
import os
import requests
import logging
import json
import re
from typing import Dict, List, Any, Optional


from Config_And_Entry.llm_interface import LLMInterface

class CohereClient(LLMInterface):
    """LLM client using Cohere Command R+ via Tesla-RAG API."""

# ====================================
# region 🔧 Initialization
# ====================================
    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self.api_key = (
            getattr(config, "cohere_api_key", None)
            or os.getenv("COHERE_API_KEY", "")
        )
        self.endpoint = getattr(config, "cohere_endpoint", "https://api.cohere.ai/v1/chat")
        self.model = getattr(config, "cohere_model", "command-r-plus")
        self.timeout = int(getattr(config, "llm_http_timeout", os.getenv("LLM_HTTP_TIMEOUT", "60")))
        self.logger = logging.getLogger("tesla_rag.llm.cohere")
# endregion


# ====================================
# region ✍️ Core Generation
# ====================================
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = 0.3,
        max_tokens: Optional[int] = 1024,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Unified generation endpoint.
        Uses system prompt if provided, otherwise falls back to simple completion.
        """
        final_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        return self._simple_completion(
            prompt=final_prompt,
            temperature=temperature or 0.3,
            max_tokens=max_tokens or 1024,
        )

    def _simple_completion(
        self,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 1024
    ) -> Dict[str, Any]:
        """
        Low-level wrapper for prompt-only completion (no system prompt logic).
        """
        if not self.api_key:
            return {"text": "", "error": "Missing COHERE_API_KEY"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "message": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_history": [],
        }

        try:
            response = requests.post(self.endpoint, headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            return {
                "text": data.get("text", ""),
                "tokens_used": data.get("token_count", 0),
            }
        except Exception as e:
            self.logger.error(f"[CohereClient] ❌ Error calling Cohere API: {e}")
            return {"text": "", "error": str(e)}
        
    def simple_completion(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> Dict[str, Any]:
        """
        Implements the abstract method from LLMInterface using internal _simple_completion.
        """
        return self._simple_completion(prompt=prompt, temperature=temperature, max_tokens=max_tokens)

    # endregion

# endregion


# ====================================
# region 📚 Context-Aware Question Answering
# ====================================
    # 3 - Contextual answering
    def answer_with_context(self, query: str, context: List[str]) -> Dict[str, Any]:
        if not context:
            return {"text": "", "error": "No context provided."}

        system_prompt = (
            "You are a financial analyst assistant specializing in Tesla financial data.\n"
            "Answer the user's question based ONLY on the provided context.\n"
            "Include metrics, sources, and keep it factual."
        )

        prompt = self._format_prompt(query, context)
        return self.generate(prompt=prompt, system_prompt=system_prompt)

# endregion


# ====================================
# region 📊 Financial Analysis
# ====================================
    # 5 - Financial analysis generation
    def complete_financial_analysis(self, text: str) -> Dict[str, Any]:
        system_prompt = (
            "You are a financial analyst specializing in Tesla financial reports.\n"
            "Extract key financial metrics including revenue, profit margins, vehicle deliveries, etc.\n"
            "Format your response with clear sections:\n"
            "1. SUMMARY\n2. KEY METRICS\n3. RAW DATA"
        )
        prompt = f"Analyze the following financial information from Tesla:\n\n{text}"
        return self.generate(prompt=prompt, system_prompt=system_prompt)
# endregion


# ====================================
# region 🔁 Reranking Support
# ====================================
    # 4 - Rerank documents
    def rerank(self, query: str, documents: List[str]) -> List[Dict[str, Any]]:
        if not self.api_key:
            return [{"text": doc, "score": 0.0} for doc in documents]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "query": query,
            "documents": [{"text": doc} for doc in documents],
            "model": "rerank-english-v2.0"
        }

        try:
            response = requests.post(
                "https://api.cohere.ai/v1/rerank",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            results = data.get("results", [])

            return sorted(
                [
                    {
                        "text": documents[r["index"]],
                        "score": r["relevance_score"]
                    } for r in results
                ],
                key=lambda x: x["score"],
                reverse=True
            )
        except Exception as e:
            self.logger.error(f"[CohereClient] ❌ Rerank failed: {e}")
            return [{"text": doc, "score": 0.0} for doc in documents]
# endregion


# ====================================
# region 🖼️ Vision (Unsupported)
# ====================================
    # 7 - Vision not supported
    def analyze_slide_with_vision(self, image_path: str) -> Dict[str, Any]:
        return {"error": "Vision not supported in this client."}
    
    def vision_extract_text(self, image: str, prompt: Optional[str] = None) -> Dict[str, Any]:
        return {"error": "Vision not supported in CohereClient."}


# endregion

# ====================================
# region 🔍TODO Model Introspection (Optional)
# ====================================
# get_model_info(), get_token_usage(), etc.
# endregion

# ====================================
# region 📦 Structured Data Extraction
# ====================================
    # 6 - Structured data extraction
    def extract_structured_data(self, text: str) -> Dict[str, Any]:
        system_prompt = (
            "Extract structured JSON with the following keys:\n"
            '- "period": (e.g., 2023 Q1)\n'
            '- "metric": (e.g., Gross Margin)\n'
            '- "value": (numeric value with unit if relevant)\n'
            "Only include what is explicitly mentioned."
        )
        prompt = f"Extract the financial data from this text:\n\n{text}"
        result = self.generate(prompt=prompt, system_prompt=system_prompt)

        try:
            json_match = self._extract_json_from_text(result["text"])
            if json_match:
                result["parsed_data"] = json.loads(json_match)
            else:
                result["parsed_data"] = None
                result["parse_error"] = "No JSON found"
        except json.JSONDecodeError as e:
            result["parsed_data"] = None
            result["parse_error"] = f"JSON decode error: {e}"
            result["raw_response"] = result.get("text", "")

        return result

    # Alias for compatibility with older interfaces
    structured_extraction = extract_structured_data  # Alias

# endregion



# ====================================
# region 🧰 Internal Helpers
# ====================================
    # 🔍 Helper – JSON extraction
    def _extract_json_from_text(self, text: str) -> Optional[str]:
        """
        Attempts to extract a valid JSON object from a text blob.
        """
        match = re.search(r"{(?:[^{}]|{(?:[^{}]|{[^{}]*})*})*}", text, re.DOTALL)
        if not match:
            return None

        try:
            json.loads(match.group(0))  # Test if it's valid JSON
            return match.group(0)
        except json.JSONDecodeError:
            return None


    def _format_prompt(self, query: str, context: List[str]) -> str:
        """
        Formats the prompt by combining the user query with multiple context chunks.

        Args:
            query (str): The user's question.
            context (List[str]): List of context strings from retrieved documents.

        Returns:
            str: Formatted prompt ready for LLM input.
        """
        formatted_context = "\n\n---\n\n".join(
            [f"Context {i + 1}:\n{chunk}" for i, chunk in enumerate(context)]
        )
        return f"Question: {query}\n\nContext:\n{formatted_context}"

# endregion

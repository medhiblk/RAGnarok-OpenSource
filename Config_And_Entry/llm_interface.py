# Config_And_Entry/llm_interface.py

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class LLMInterface(ABC):
    """
    Abstract base class for all LLM clients (OpenAI, Ollama, Cohere, etc.)
    Each implementation must provide core methods for generation, context-aware answering,
    structured extraction, reranking, and optionally slide analysis (for GPT-4 Vision).
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        General-purpose text generation with optional system prompt and parameters.
        Returns a structured dictionary with output and metadata.
        """
        pass

    @abstractmethod
    def simple_completion(
        self,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 1024
    ) -> Dict[str, Any]:
        """
        Quick wrapper for generate(), used for simple completions without system prompt.
        """
        pass

    @abstractmethod
    def answer_with_context(
        self,
        query: str,
        context: List[str]
    ) -> Dict[str, Any]:
        """
        Given a user query and a list of context strings, produce a relevant answer.
        """
        pass

    @abstractmethod
    def complete_financial_analysis(
        self,
        text: str
    ) -> Dict[str, Any]:
        """
        Analyze a financial paragraph or section and return structured insights.
        """
        pass

    @abstractmethod
    def extract_structured_data(
        self,
        text: str
    ) -> Dict[str, Any]:
        """
        Extract structured JSON data from a natural language financial passage.
        """
        pass

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Rank the list of documents based on their relevance to the query.
        Returns a list of dicts: { "text": doc, "score": float }
        """
        pass

    @abstractmethod
    def analyze_slide_with_vision(
        self,
        image_path: str
    ) -> Dict[str, Any]:
        """
        Analyze a slide image using vision capabilities (only supported for some LLMs).
        Should return a structured summary or an error if unsupported.
        """
        pass

    @abstractmethod
    def vision_extract_text(
        self,
        image: str,
        prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze a slide image using multimodal vision + prompt (if supported).
        Returns extracted financial insights and metrics.
        """
        pass

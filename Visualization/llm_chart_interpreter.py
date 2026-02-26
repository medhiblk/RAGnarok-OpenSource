# llm_chart_interpreter.py
from typing import Dict, Any
import json
import re
import logging


class LLMChartInterpreter:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.logger = logging.getLogger("chart_interpreter")

    def interpret_chart_request(self, user_prompt: str) -> Dict[str, Any]:
        """
        Interpret a user request using an LLM to generate a chart configuration.
        """
        prompt = f"""
You are a financial chart assistant. Based on the following user request, return a JSON config with:
- chart_type: 'line', 'bar', or 'pie'
- metrics: list of financial metrics (e.g. ['revenue', 'net_income'])
- periods: list of time periods (e.g. ['2023Q1', '2023Q2'])
- title: short title for the chart

User request: "{user_prompt}"

Respond ONLY with valid JSON.
        """
        try:
            response = self.llm_client.simple_completion(prompt)
            content = response.get("text", "").strip()
            json_text = self._extract_json(content)
            return json.loads(json_text)
        except Exception as e:
            self.logger.error(f"Interpretation failed: {e}")
            return {
                "chart_type": "line",
                "metrics": [],
                "periods": [],
                "title": "Invalid Chart Config",
            }

    def _extract_json(self, text: str) -> str:
        """
        Extracts the first JSON object from text, ignoring extra wrapping text.
        """
        try:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            return match.group(0) if match else text
        except Exception as e:
            self.logger.warning(f"Failed to extract JSON: {e}")
            return text

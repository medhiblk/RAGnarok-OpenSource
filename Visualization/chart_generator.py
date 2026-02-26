# chart_generator.py
import matplotlib.pyplot as plt
from typing import Dict, Any
import os
import json
import re


class ChartGenerator:
    def __init__(self, output_dir: str = "charts", llm_client=None):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.llm_client = llm_client

    def generate_chart_from_prompt(self, user_prompt: str, data: Dict[str, Dict[str, float]]):
        """
        Generate chart directly from user prompt using LLM + data.
        """
        chart_config = self._interpret_prompt_with_llm(user_prompt)
        if not chart_config:
            print("❌ Failed to interpret chart config from prompt.")
            return None

        return self.generate_chart(data, chart_config)


    def _interpret_prompt_with_llm(self, prompt: str) -> Dict[str, Any]:
        """
        Call LLM to interpret the prompt into a chart config dict.
        """
        if not self.llm_client:
            print("⚠️ No LLM client provided.")
            return {}

        system_prompt = (
            "You are a financial chart assistant. Convert the user's financial chart request into a JSON config with:\n"
            "- chart_type: 'line', 'bar' or 'pie'\n"
            "- metrics: list of metric names\n"
            "- periods: list of time periods (e.g. '2023Q1')\n"
            "- title: string title for the chart\n"
            "Return only valid JSON."
        )
        full_prompt = system_prompt + f'\n\nUser request: "{prompt}"'
        try:
            response = self.llm_client.simple_completion(full_prompt)
            text = response.get("text", "").strip()
            json_text = self._extract_json_from_text(text)
            return json.loads(json_text)
        except Exception as e:
            print(f"❌ Error interpreting prompt with LLM: {e}")
            return {}

    def _extract_json_from_text(self, text: str) -> str:
        """Extract JSON block from LLM output if it contains extra text."""
        try:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            return match.group(0) if match else text
        except Exception:
            return text

    def generate_chart(self, data: Dict[str, Dict[str, float]], chart_config: Dict[str, Any]):
        chart_type = chart_config.get("chart_type", "line")
        metrics = chart_config.get("metrics", [])
        periods = chart_config.get("periods", [])
        title = chart_config.get("title", "")

        if not metrics or not periods:
            print("❗️ Missing metrics or periods, cannot generate chart.")
            return

        if chart_type == "bar":
            self._generate_bar_chart(data, metrics, periods, title)
        elif chart_type == "pie":
            self._generate_pie_chart(data, metrics, periods, title)
        else:
            self._generate_line_chart(data, metrics, periods, title)

    def _generate_line_chart(self, data, metrics, periods, title):
        plt.figure(figsize=(10, 5))
        for metric in metrics:
            y = [data.get(p, {}).get(metric, 0) for p in periods]
            plt.plot(periods, y, marker="o", label=metric)
        plt.title(title)
        plt.xlabel("Period")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"{title.replace(' ', '_')}.png")
        plt.savefig(path)
        plt.show()
        print(f"✅ Chart saved to: {path}")

    def _generate_bar_chart(self, data, metrics, periods, title):
        pass

        x = range(len(periods))
        width = 0.8 / len(metrics)

        plt.figure(figsize=(10, 5))
        for i, metric in enumerate(metrics):
            y = [data.get(p, {}).get(metric, 0) for p in periods]
            plt.bar([val + i * width for val in x], y, width=width, label=metric)

        plt.xticks([val + width for val in x], periods)
        plt.title(title)
        plt.xlabel("Period")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"{title.replace(' ', '_')}.png")
        plt.savefig(path)
        plt.show()
        print(f"✅ Chart saved to: {path}")

    def _generate_pie_chart(self, data, metrics, periods, title):
        metric_totals = {}
        for metric in metrics:
            total = sum(data.get(p, {}).get(metric, 0) for p in periods)
            metric_totals[metric] = total

        labels = list(metric_totals.keys())
        values = list(metric_totals.values())

        plt.figure(figsize=(6, 6))
        plt.pie(values, labels=labels, autopct="%1.1f%%", startangle=140)
        plt.title(title)
        plt.tight_layout()
        path = os.path.join(self.output_dir, f"{title.replace(' ', '_')}.png")
        plt.savefig(path)
        plt.show()
        print(f"✅ Chart saved to: {path}")

    def export_html(self, chart_id: str, html_code: str):
        html_path = os.path.join(self.output_dir, f"{chart_id}.html")
        with open(html_path, "w") as f:
            f.write(html_code)
        print(f"📄 HTML chart saved to: {html_path}")

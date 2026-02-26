# financial_analyzer_final.py
"""
Fusion entre :
- Ta version originale riche en logique métier (LLM fallback, key metrics, vehicle, ratios...)
- La version DeepSeek plus propre et modulaire (prompts, dataclass config, extraction LLM)
"""

import os
import re
import json
import logging
from datetime import datetime
from typing import Dict, List, Any
from dataclasses import dataclass

from Financial_Utilities.table_processors import TableProcessorFactory
from Config_And_Entry.config import TeslaFinanceConfig
from Document_Processing.document_processor import DocumentProcessor


# region ⚙️ Utility: Decorator


def fallback_to_llm(table_type):
    def decorator(fn):
        def wrapper(self, table):
            try:
                result = fn(self, table)
                return result if result else self._extract_financial_data_with_llm(table, table_type)
            except Exception as e:
                logging.warning(f"Fallback LLM for {table_type} due to error: {e}")
                return self._extract_financial_data_with_llm(table, table_type)

        return wrapper

    return decorator


# ───────────── ANALYSEUR PRINCIPAL ─────────────


class FinancialAnalyzer:
    # region 🚀 Init & Setup
    def __init__(self, config: TeslaFinanceConfig, llm_client, document_processor):
        self.config = config
        self.llm_client = llm_client
        self.document_processor = document_processor
        self.logger = logging.getLogger("tesla_rag.financial_analyzer")
        self.table_processor = TableProcessorFactory()
        self._setup_directories()

    def _setup_directories(self):
        os.makedirs(os.path.join(self.config.output_dir, "analysis_results"), exist_ok=True)
        os.makedirs(os.path.join(self.config.output_dir, "batch_summaries"), exist_ok=True)

    # endregion

    # region 📄 Document-level Analysis

    def analyze_document(self, file_path: str) -> Dict[str, Any]:
        try:
            text = self.document_processor.extract_text_from_pdf(file_path)
            tables = self.document_processor.extract_tables_from_pdf(file_path)
            metadata = self.document_processor.extract_document_metadata(file_path)

            if text:
                chunks = self.document_processor.chunk_text(text, max_tokens=3000)
                context = chunks[0] if chunks else ""
                for table in tables[:2]:
                    context += f"\n\n{table.get('table_text', '')}"

                prompt = self._build_analysis_prompt(context)
                analysis = self.llm_client.complete_financial_analysis(prompt)
            else:
                analysis = {}

            financial_data = self._process_tables(tables)

            result = {
                "metadata": metadata,
                "financial_data": financial_data,
                "llm_analysis": analysis,
                "file_path": file_path,
            }

            self._save_results(result, metadata)
            return result

        except Exception as e:
            self.logger.error(f"Document analysis failed: {e}")
            return {"error": str(e), "file_path": file_path}

    def analyze_multiple_documents(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Analyze multiple financial documents in batch mode.

        Args:
            file_paths: List of paths to PDF files

        Returns:
            List of analysis result dictionaries
        """
        results = []

        for file_path in file_paths:
            self.logger.info(f"Analyzing document: {file_path}")

            # Skip non-PDF files
            if not file_path.lower().endswith(".pdf"):
                self.logger.warning(f"Skipping non-PDF file: {file_path}")
                continue

            # Analyze document
            result = self.analyze_document(file_path)
            results.append(result)

        # Generate summary report
        self._generate_batch_summary(results)

        return results

    def _generate_batch_summary(self, results: List[Dict[str, Any]]) -> None:
        """
        Generate summary report for batch analysis.

        Args:
            results: List of analysis result dictionaries
        """
        try:
            # Create output directory if it doesn't exist
            output_dir = os.path.join(self.config.output_dir, "batch_summaries")
            os.makedirs(output_dir, exist_ok=True)

            # Generate timestamp for the report
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # Extract basic statistics
            total_documents = len(results)
            successful_analyses = sum(1 for r in results if "error" not in r)

            # Create summary report
            summary = {
                "timestamp": timestamp,
                "total_documents": total_documents,
                "successful_analyses": successful_analyses,
                "failed_analyses": total_documents - successful_analyses,
                "documents": [
                    {
                        "filename": r.get("filename", "unknown"),
                        "status": "success" if "error" not in r else "error",
                        "error": r.get("error") if "error" in r else None,
                        "metrics_extracted": len(r.get("key_metrics", {})),
                        "file_path": r.get("file_path"),
                    }
                    for r in results
                ],
            }

            # Save summary to JSON file
            output_file = os.path.join(output_dir, f"batch_summary_{timestamp}.json")

            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, default=str)

            self.logger.info(f"Batch summary saved to {output_file}")

        except Exception as e:
            self.logger.error(f"Error generating batch summary: {e}")

    def _save_results(self, results: Dict[str, Any], metadata: Dict[str, Any]) -> None:
        try:
            output_dir = os.path.join(self.config.output_dir, "analysis_results")
            os.makedirs(output_dir, exist_ok=True)
            fname = metadata.get("source", "unknown").replace(".pdf", "").replace(" ", "_")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(output_dir, f"{fname}_analysis_{timestamp}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            self.logger.info(f"Saved: {path}")
        except Exception as e:
            self.logger.error(f"Saving failed: {e}")

    # endregion

    # region 📊 Table Processing & Classification
    def _process_tables(self, tables: List[Dict]) -> Dict[str, Any]:
        """
        Process raw tables extracted from documents, classify and extract relevant data.
        Returns a dictionary with keys for each table type and an 'other_tables' list for unclassified or failed tables.
        """
        # Initialize result structure for all expected table types
        financial_data: Dict[str, Any] = {
            "income_statement": {},
            "balance_sheet": {},
            "cash_flow": {},
            "vehicle_metrics": {},
            "other_tables": [],
        }

        for idx, table in enumerate(tables):
            table_type = self._classify_table(table)  # e.g., via LLM or heuristics
            processor = self.table_processor.get_processor(table_type)
            try:
                extracted_data = processor.extract(table)
                schema = self._get_json_schema(table_type)
                required_keys = schema.get("required", [])

                # Vérifie si certaines clés obligatoires sont manquantes
                missing_keys = [k for k in required_keys if k not in extracted_data]

                if missing_keys:
                    llm_data = self._extract_financial_data_with_llm(table, table_type)
                    final_data = {**llm_data, **extracted_data}  # priorité au processor
                else:
                    final_data = extracted_data

                if final_data:
                    financial_data[table_type].update(final_data)
                else:
                    financial_data["other_tables"].append(
                        {"index": idx, "type": table_type, "error": "Extraction failed"}
                    )

            except Exception as e:
                self.logger.warning(f"Table {idx} failed: {e}")
                financial_data["other_tables"].append(
                    {"index": idx, "type": table_type, "error": str(e)}
                )

        return financial_data  # ✅ Ajout fondamental pour respecter le type de retour


    # Classify table
    def _classify_table(self, table: Dict) -> str:
        table_text = table.get("table_text", "")
        rule_based = {
            "income_statement": ["income", "revenue", "profit"],
            "balance_sheet": ["assets", "liabilities", "equity"],
            "cash_flow": ["cash flow", "financing"],
            "vehicle_metrics": ["model", "cybertruck", "deliveries"],
        }
        for key, keywords in rule_based.items():
            if any(k in table_text.lower() for k in keywords):
                return key
        return self._llm_classify_table(table_text)

    def _llm_classify_table(self, table_text: str) -> str:
        valid_types = ["income_statement", "balance_sheet", "cash_flow", "vehicle_metrics"]

        prompt = f"""
        Classify this Tesla table. Return only one of: {valid_types}.
        
        Table:
        {table_text}
        """.strip()

        response = self.llm_client.simple_completion(prompt)
        prediction = response.get("text", "").strip().lower()

        if prediction not in valid_types:
            self.logger.warning(f"⚠️ LLM returned unknown table type: '{prediction}' → fallback to 'other_tables'")
            return "other_tables"

        return prediction

    def _extract_financial_data_with_llm(self, table: Dict, table_type: str) -> Dict[str, Any]:
        table_text = table.get("table_text", "")
        schema = self._get_json_schema(table_type)
        prompt = f"""
        Extract Tesla financial data from this {table_type} table.
        Required fields: {list(schema.get('properties', {}).keys())}
        Return ONLY JSON matching this schema: {schema}
        Table:
        {table_text}
        """
        response = self.llm_client.structured_extraction(prompt, schema)
        return response.get("parsed_data", {})

    def _get_json_schema(self, table_type: str) -> Dict:
        # TODO: Externalize schemas into schemas.json for flexibility
        schemas = {
            "income_statement": {
                "type": "object",
                "properties": {
                    "revenue": {"type": "number"},
                    "gross_profit": {"type": "number"},
                    "operating_income": {"type": "number"},
                    "net_income": {"type": "number"},
                    "earnings_per_share": {"type": "number"},
                },
                "required": ["revenue", "net_income"],
            },
            "balance_sheet": {
                "type": "object",
                "properties": {
                    "total_assets": {"type": "number"},
                    "total_liabilities": {"type": "number"},
                    "stockholders_equity": {"type": "number"},
                    "current_assets": {"type": "number"},
                    "current_liabilities": {"type": "number"},
                },
                "required": ["total_assets", "total_liabilities"],
            },
            "cash_flow": {
                "type": "object",
                "properties": {
                    "net_cash_from_operating_activities": {"type": "number"},
                    "net_cash_used_in_investing_activities": {"type": "number"},
                    "net_cash_used_in_financing_activities": {"type": "number"},
                    "free_cash_flow": {"type": "number"},
                },
                "required": ["net_cash_from_operating_activities"],
            },
            "vehicle_metrics": {
                "type": "object",
                "properties": {
                    "model_3_deliveries": {"type": "number"},
                    "model_y_deliveries": {"type": "number"},
                    "cybertruck_deliveries": {"type": "number"},
                    "production_total": {"type": "number"},
                    "deliveries_total": {"type": "number"},
                },
                "required": ["deliveries_total"],
            },
        }

        return schemas.get(table_type, {})

    # endregion

    # region 📈 Comparative Analysis & Ratios

    def extract_comparative_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Extract comparative metrics across multiple documents for trend analysis.

        Args:
            results: List of analysis result dictionaries

        Returns:
            Dictionary with comparative metrics
        """
        try:
            comparative_metrics = {
                "revenue_trend": {},
                "profit_margin": {},
                "vehicle_production": {},
                "vehicle_deliveries": {},
                "key_ratios": {},
            }

            # Extract metrics from each document
            for result in results:
                if "error" in result:
                    continue

                # Extract document period (year/quarter)
                period = self._extract_document_period(result)
                if not period:
                    continue

                # Extract revenue
                financial_data = result.get("financial_data", {})
                income_statement = financial_data.get("income_statement", {})

                # For each period in the income statement (could be multiple)
                for period_key, period_data in income_statement.items():
                    # Normalize period key
                    normalized_period = self._normalize_period_name(period_key, period)

                    # Extract revenue
                    if "revenue" in period_data:
                        comparative_metrics["revenue_trend"][normalized_period] = period_data["revenue"]

                    # Calculate profit margin if possible
                    if "revenue" in period_data and "net_income" in period_data and period_data["revenue"] != 0:
                        profit_margin = (period_data["net_income"] / period_data["revenue"]) * 100
                        comparative_metrics["profit_margin"][normalized_period] = round(profit_margin, 2)

                # Extract vehicle metrics
                vehicle_metrics = financial_data.get("vehicle_metrics", {})

                for period_key, period_data in vehicle_metrics.items():
                    normalized_period = self._normalize_period_name(period_key, period)

                    # Extract production totals
                    if "production" in period_data and "total" in period_data["production"]:
                        comparative_metrics["vehicle_production"][normalized_period] = period_data["production"][
                            "total"
                        ]

                    # Extract delivery totals
                    if "deliveries" in period_data and "total" in period_data["deliveries"]:
                        comparative_metrics["vehicle_deliveries"][normalized_period] = period_data["deliveries"][
                            "total"
                        ]

                # Calculate key financial ratios
                key_ratios = self._calculate_financial_ratios(result)
                if key_ratios:
                    comparative_metrics["key_ratios"][period] = key_ratios

            return comparative_metrics

        except Exception as e:
            self.logger.error(f"Error extracting comparative metrics: {e}")
            return {}

    def _calculate_financial_ratios(self, result: Dict[str, Any]) -> Dict[str, float]:
        """
        Calculate key financial ratios from the analysis data.

        Args:
            result: Analysis result dictionary

        Returns:
            Dictionary of financial ratios
        """
        ratios = {}
        financial_data = result.get("financial_data", {})

        # Get the first period from income statement (assuming most recent/relevant)
        income_statement = financial_data.get("income_statement", {})
        if not income_statement:
            return ratios

        # Get the first period key (usually the most recent)
        period_key = next(iter(income_statement), None)
        if not period_key:
            return ratios

        income_data = income_statement[period_key]

        # Get balance sheet data for same period if available
        balance_sheet = financial_data.get("balance_sheet", {})
        balance_data = balance_sheet.get(period_key, {})

        # Calculate gross margin
        if "revenue" in income_data and "gross_profit" in income_data and income_data["revenue"] != 0:
            gross_margin = (income_data["gross_profit"] / income_data["revenue"]) * 100
            ratios["gross_margin"] = round(gross_margin, 2)

        # Calculate operating margin
        if "revenue" in income_data and "operating_income" in income_data and income_data["revenue"] != 0:
            operating_margin = (income_data["operating_income"] / income_data["revenue"]) * 100
            ratios["operating_margin"] = round(operating_margin, 2)

        # Calculate net margin
        if "revenue" in income_data and "net_income" in income_data and income_data["revenue"] != 0:
            net_margin = (income_data["net_income"] / income_data["revenue"]) * 100
            ratios["net_margin"] = round(net_margin, 2)

        # Calculate return on assets (ROA)
        if "net_income" in income_data and "total_assets" in balance_data and balance_data["total_assets"] != 0:
            roa = (income_data["net_income"] / balance_data["total_assets"]) * 100
            ratios["return_on_assets"] = round(roa, 2)

        # Calculate return on equity (ROE)
        if (
            "net_income" in income_data
            and "stockholders_equity" in balance_data
            and balance_data["stockholders_equity"] != 0
        ):
            roe = (income_data["net_income"] / balance_data["stockholders_equity"]) * 100
            ratios["return_on_equity"] = round(roe, 2)

        # Calculate current ratio
        if (
            "current_assets" in balance_data
            and "current_liabilities" in balance_data
            and balance_data["current_liabilities"] != 0
        ):
            current_ratio = balance_data["current_assets"] / balance_data["current_liabilities"]
            ratios["current_ratio"] = round(current_ratio, 2)

        return ratios

    def _normalize_period_name(self, period_key: str, document_period: str) -> str:
        """
        Normalize period name for consistent comparison.

        Args:
            period_key: Original period key from table
            document_period: Overall document period

        Returns:
            Normalized period string
        """
        # Check if period_key already contains a year
        year_match = re.search(r"(20\d{2})", period_key)
        if year_match:
            # Check if it contains a quarter
            quarter_match = re.search(r"Q([1-4])", period_key, re.IGNORECASE)
            if quarter_match:
                return f"{year_match.group(1)}Q{quarter_match.group(1)}"
            else:
                return year_match.group(1)

        # If no year in period_key, use document_period
        if document_period:
            # If period_key contains quarter reference but no year
            quarter_match = re.search(r"Q([1-4])", period_key, re.IGNORECASE)
            if quarter_match:
                # Extract year from document_period
                doc_year_match = re.search(r"(20\d{2})", document_period)
                if doc_year_match:
                    return f"{doc_year_match.group(1)}Q{quarter_match.group(1)}"

        # Return original if we can't normalize
        return period_key

    def _extract_document_period(self, result: Dict[str, Any]) -> str:
        """
        Extract the reporting period from document metadata.

        Args:
            result: Analysis result dictionary

        Returns:
            Period string (e.g., "2023Q1" or "2022")
        """
        metadata = result.get("metadata", {})

        # Try to extract from filename
        filename = metadata.get("source", "")

        # Look for year and quarter pattern (e.g., 2023Q1, 2023-Q1, etc.)
        year_quarter_match = re.search(r"(20\d{2})[\s\-_]?Q([1-4])", filename, re.IGNORECASE)
        if year_quarter_match:
            year = year_quarter_match.group(1)
            quarter = year_quarter_match.group(2)
            return f"{year}Q{quarter}"

        # Look for year pattern
        year_match = re.search(r"(20\d{2})", filename)
        if year_match:
            return year_match.group(1)

        # Try to extract from document text or summary
        summary = result.get("summary", "")
        year_quarter_match = re.search(r"(20\d{2})[\s\-_]?Q([1-4])", summary, re.IGNORECASE)
        if year_quarter_match:
            year = year_quarter_match.group(1)
            quarter = year_quarter_match.group(2)
            return f"{year}Q{quarter}"

        # Default to unknown
        return ""

    # endregion

    # region 🧠 LLM-Fallback Decorators (per table type)

    # ✅ Decorator for fallback to LLM

    @fallback_to_llm("income_statement")
    def _extract_from_income_statement(self, table):
        processor = TableProcessorFactory.create("income_statement")
        return processor.extract(table)

    @fallback_to_llm("balance_sheet")
    def _extract_from_balance_sheet(self, table):
        processor = TableProcessorFactory.create("balance_sheet")
        return processor.extract(table)

    @fallback_to_llm("cash_flow")
    def _extract_from_cash_flow(self, table):
        processor = TableProcessorFactory.create("cash_flow")
        return processor.extract(table)

    @fallback_to_llm("equity_statement")
    def _extract_from_equity_statement(self, table):
        processor = TableProcessorFactory.create("equity_statement")
        return processor.extract(table)

    # endregion

    # region 🎯 Key Metrics Extraction & Chunk Analysis

    def _build_analysis_prompt(self, context: str) -> str:
        return f"""
        Analyze this Tesla financial report excerpt. Focus on:
        1. Key financial trends
        2. Notable changes from previous periods
        3. Business highlights
        4. Potential risks/opportunities

        Respond with JSON containing:
        - summary (string)
        - key_metrics (dict)
        - business_highlights (list)
        - risks_opportunities (list)

        Context:
        {context}
        """

    def _extract_key_metrics(self, analysis_text: str) -> Dict[str, Any]:
        """
        Extract key metrics from analysis text.

        Args:
            analysis_text: Text from LLM analysis

        Returns:
            Dictionary of key metrics
        """
        key_metrics = {}

        # Extract KEY METRICS section
        metrics_match = re.search(
            r"KEY METRICS:?\s*(.*?)(?=FINANCIAL DATA:|$)",
            analysis_text,
            re.DOTALL | re.IGNORECASE,
        )

        if metrics_match:
            metrics_text = metrics_match.group(1).strip()

            # Extract metrics in format "Metric Name: Value"
            metrics_pattern = re.compile(
                r"([\w\s]+):\s*([$€£¥]?[\d,.]+%?(?:\s*(?:million|billion|M|B|k))?)",
                re.MULTILINE,
            )

            for match in metrics_pattern.finditer(metrics_text):
                metric_name = match.group(1).strip()
                metric_value = match.group(2).strip()

                # Try to convert to numeric if possible
                try:
                    # Remove currency symbols and convert K/M/B to actual numbers
                    cleaned_value = metric_value.replace("$", "").replace("€", "").replace("£", "").replace("¥", "")

                    if "billion" in cleaned_value.lower() or "B" in cleaned_value:
                        cleaned_value = cleaned_value.replace("billion", "").replace("B", "").strip()
                        numeric_value = float(cleaned_value.replace(",", "")) * 1_000_000_000
                    elif "million" in cleaned_value.lower() or "M" in cleaned_value:
                        cleaned_value = cleaned_value.replace("million", "").replace("M", "").strip()
                        numeric_value = float(cleaned_value.replace(",", "")) * 1_000_000
                    elif "k" in cleaned_value.lower():
                        cleaned_value = cleaned_value.replace("k", "").strip()
                        numeric_value = float(cleaned_value.replace(",", "")) * 1_000
                    else:
                        numeric_value = float(cleaned_value.replace(",", "").replace("%", ""))

                    # Keep percentage symbol information
                    if "%" in metric_value:
                        metric_value = {"value": numeric_value, "unit": "percentage"}
                    else:
                        metric_value = {
                            "value": numeric_value,
                            "unit": (
                                "currency"
                                if any(symbol in match.group(2) for symbol in ["$", "€", "£", "¥"])
                                else "number"
                            ),
                        }
                except:
                    # Keep as string if conversion fails
                    pass

                key_metrics[metric_name] = metric_value

        return key_metrics

    def analyze_chunks(self, chunks: List[str]) -> List[Dict[str, Any]]:
        """
        Utilise le LLM pour analyser une liste de morceaux de texte (chunks).

        Args:
            chunks (List[str]): Les morceaux de texte à analyser.

        Returns:
            List[Dict[str, Any]]: Liste de résultats analysés retournés par le LLM.
        """
        results = []
        for chunk in chunks:
            result = self.llm_client.generate(prompt=chunk)
            results.append(result)
        return results


# endregion

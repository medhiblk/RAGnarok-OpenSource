# Financial_Analysis/table_processors.py
"""
Enhanced Table Processors for TeslaFinanceRAG
- Improved error handling
- Advanced table parsing
- Type safety
- Configurable processing
"""

import re
import logging
import pandas as pd
from typing import Dict, Any, Optional
from Financial_Utilities.financial_utils import normalize_metric_name, convert_currency

# Configure logging
logger = logging.getLogger(__name__)

# region 📦 Base Table Processor


class BaseTableProcessor:
    """Abstract base class for table processors with common functionality"""

    # Base processor (commune)
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.required_columns = self.config.get("required_columns", [])
        self.currency_conversion = self.config.get("currency_conversion", False)

    def extract(self, table: Dict[str, Any]) -> Dict[str, Any]:
        """Main extraction method to be implemented by subclasses"""
        self._validate_table(table)
        return self._process_table(table)

    def _validate_table(self, table: Dict[str, Any]) -> None:
        df = table.get("dataframe")
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Expected a pandas DataFrame in 'dataframe' key of table")

        if not self.required_columns:
            return  # Aucun test à faire

        first_col = df.iloc[:, 0].astype(str).str.lower()

        missing = [col for col in self.required_columns if not any(col.lower() in val for val in first_col)]

        if missing:
            raise ValueError(f"Missing required metrics: {missing}")

    def _process_table(self, table: Dict[str, Any]) -> Dict[str, Any]:
        """Template method for table processing"""
        df = table["dataframe"]
        result = {}

        for _, row in df.iterrows():
            try:
                metric = self._process_metric_name(row.iloc[0])
                for period in df.columns[1:]:
                    value = self._process_value(row[period])
                    if value is not None:
                        result.setdefault(period, {})[metric] = value
            except Exception as e:
                logger.warning(f"Error processing row {row.iloc[0]}: {str(e)}")
                continue

        return result

    def _process_metric_name(self, raw_name: str) -> str:
        """Normalize metric name with additional processing"""
        return normalize_metric_name(str(raw_name))

    def _process_value(self, raw_value: Any) -> Optional[float]:
        """Convert and validate table values"""
        try:
            if pd.isna(raw_value):
                return None

            if isinstance(raw_value, str):
                # Handle currency symbols and commas
                value_str = raw_value.replace("$", "").replace(",", "").strip()
                value = float(value_str)
            else:
                value = float(raw_value)

            if self.currency_conversion:
                return convert_currency(value, self.config["target_currency"])
            return value
        except (ValueError, TypeError):
            logger.warning(f"Could not convert value: {raw_value}")
            return None


# endregion

# region 📊 Income Statement Processor


class IncomeStatementProcessor(BaseTableProcessor):
    """Processor for income statements with specific validations"""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.required_columns = ["Revenue", "Gross Profit", "Net Income"]


# endregion

# region 📉 Balance Sheet Processor


class BalanceSheetProcessor(BaseTableProcessor):
    """Processor for balance sheets with asset/liability separation"""

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.required_columns = ["Total Assets", "Total Liabilities", "Equity"]

    def _process_table(self, table: Dict[str, Any]) -> Dict[str, Any]:
        df = table.get("dataframe")
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Invalid or missing DataFrame in table")

        result = {}

        for _, row in df.iterrows():
            try:
                metric = self._process_metric_name(row.iloc[0])
                for period in df.columns[1:]:
                    value = self._process_value(row[period])
                    if value is not None:
                        result.setdefault(period, {})[metric] = value
            except Exception as e:
                logger.warning(f"Error processing row {row.iloc[0]}: {str(e)}")
                continue

        return result


# endregion

# region 💵 Cash Flow Processor


class CashFlowProcessor(BaseTableProcessor):
    """Processor for cash flow statements with operating/investing/financing separation"""

    def _process_metric_name(self, raw_name: str) -> str:
        name = super()._process_metric_name(raw_name)
        if "operating" in name.lower():
            return f"Operating_{name}"
        elif "investing" in name.lower():
            return f"Investing_{name}"
        elif "financing" in name.lower():
            return f"Financing_{name}"
        return name


# endregion

# region 🚗 Vehicle Metrics Processor


class VehicleMetricsProcessor(BaseTableProcessor):
    """Specialized processor for Tesla vehicle production/delivery metrics"""

    def _process_metric_name(self, raw_name: str) -> str:
        name = str(raw_name).lower()
        if "production" in name:
            model = self._extract_model(name)
            return f"production_{model}" if model else "production_total"
        elif "deliveries" in name or "delivered" in name:
            model = self._extract_model(name)
            return f"deliveries_{model}" if model else "deliveries_total"
        return super()._process_metric_name(raw_name)

    def _extract_model(self, text: str) -> Optional[str]:
        """
        Extract vehicle model name from a given metric text using regex.
        Matches: model 3, model y, model s, model x, cybertruck (case-insensitive)
        """
        pattern = r"(model\s?[s3xy]|cybertruck)"
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            # Clean up and normalize model name
            model = match.group(1).lower().replace(" ", "_").replace("model_", "model_")
            return model
        return None


# endregion

# region 🏭 Table Processor Factory


class TableProcessorFactory:
    """Enhanced factory with configurable processors"""

    PROCESSOR_MAP = {
        "income_statement": IncomeStatementProcessor,
        "balance_sheet": BalanceSheetProcessor,
        "cash_flow": CashFlowProcessor,
        "vehicle_metrics": VehicleMetricsProcessor,
    }

    def get_processor(self, table_type: str) -> BaseTableProcessor:
        """
        Return an instance of the appropriate processor based on table type.
        Falls back to BaseTableProcessor if unknown.
        """
        processor_class = self.PROCESSOR_MAP.get(table_type.lower(), BaseTableProcessor)
        return processor_class()

    @classmethod
    def create(cls, table_type: str, config: Optional[Dict] = None) -> BaseTableProcessor:
        """Create processor with optional configuration"""
        processor_class = cls.PROCESSOR_MAP.get(table_type.lower(), BaseTableProcessor)
        return processor_class(config)

    @staticmethod
    def identify_table_type(table: Dict[str, Any]) -> str:
        """
        Heuristic-based identification of table type from header or first column.
        """
        if "dataframe" not in table or not isinstance(table["dataframe"], pd.DataFrame):
            return "unknown"

        df = table["dataframe"]
        first_col = " ".join(df.iloc[:, 0].astype(str).str.lower().values)

        if any(k in first_col for k in ["revenue", "gross profit", "net income"]):
            return "income_statement"
        elif any(k in first_col for k in ["assets", "liabilities", "equity"]):
            return "balance_sheet"
        elif any(k in first_col for k in ["operating", "investing", "cash flow"]):
            return "cash_flow"
        elif any(k in first_col for k in ["model 3", "model y", "cybertruck"]):
            return "vehicle_metrics"
        else:
            return "unknown"


# endregion

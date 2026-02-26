# financial_utils.py
# Génération de calculs et d'utilitaires financiers

import requests
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import yfinance as yf
import pandas as pd

FINANCIAL_ONTOLOGY = {
    "revenue": ["total revenue", "sales", "net sales", "top line"],
    "net_income": ["net profit", "net earnings", "bottom line"],
    "gross_profit": ["gross margin", "gross income"],
    "operating_income": ["operating profit", "ebit"],
    "earnings_per_share": ["eps", "earnings per share"],
    "cash_and_equivalents": ["cash", "cash equivalents", "cash & equivalents"],
    # Ajoutez d'autres termes financiers et leurs variantes ici
}


def normalize_metric_name(name: str) -> str:
    """
    Normalise le nom d'une métrique financière en utilisant l'ontologie définie.
    """
    from Data_Refinery.data_refinery import normalize_metric_name as _norm

    return _norm(name)


def calculate_liquidity_ratio(current_assets: float, current_liabilities: float) -> float:
    """
    Calcule le ratio de liquidité générale.
    """
    if current_liabilities == 0:
        raise ValueError("Les passifs courants ne peuvent pas être nuls.")
    return current_assets / current_liabilities


def calculate_debt_ratio(total_liabilities: float, total_assets: float) -> float:
    """
    Calcule le ratio d'endettement.
    """
    if total_assets == 0:
        raise ValueError("Les actifs totaux ne peuvent pas être nuls.")
    return total_liabilities / total_assets


def calculate_return_on_equity(net_income: float, shareholder_equity: float) -> float:
    """
    Calcule le rendement des capitaux propres.
    """
    if shareholder_equity == 0:
        raise ValueError("Les capitaux propres ne peuvent pas être nuls.")
    return net_income / shareholder_equity


def currency_conversion(amount: float, from_currency: str, to_currency: str) -> float:
    """
    Convertit un montant d'une devise à une autre en utilisant des taux de change en temps réel.
    """
    api_url = f"https://api.exchangerate-api.com/v4/latest/{from_currency}"
    response = requests.get(api_url)
    if response.status_code != 200:
        raise ConnectionError("Impossible de récupérer les taux de change.")
    rates = response.json().get("rates", {})
    if to_currency not in rates:
        raise ValueError(f"Taux de change pour {to_currency} non disponible.")
    return amount * rates[to_currency]


def analyze_trend(data: list) -> str:
    """
    Analyse la tendance des données financières fournies.
    """
    if len(data) < 2:
        raise ValueError("Au moins deux points de données sont nécessaires pour analyser une tendance.")
    trend = np.polyfit(range(len(data)), data, 1)[0]
    if trend > 0:
        return "Tendance à la hausse"
    elif trend < 0:
        return "Tendance à la baisse"
    else:
        return "Pas de tendance significative"


def plot_financial_chart(data: dict, chart_type: str = "line") -> None:
    """
    Génère un graphique financier basé sur les données fournies.
    """
    if chart_type not in ["line", "bar", "pie"]:
        raise ValueError("Type de graphique non supporté. Choisissez parmi 'line', 'bar' ou 'pie'.")

    plt.figure(figsize=(10, 6))

    if chart_type == "line":
        for key, values in data.items():
            plt.plot(values, label=key)
        plt.legend()
    elif chart_type == "bar":
        labels = list(data.keys())
        values = list(data.values())
        plt.bar(labels, values)
    elif chart_type == "pie":
        labels = list(data.keys())
        values = list(data.values())
        plt.pie(values, labels=labels, autopct="%1.1f%%")

    plt.title("Graphique Financier")
    plt.show()


# 1 Financial Metrics / ratio
def calculate_current_ratio(current_assets: float, current_liabilities: float) -> float:
    """
    Calcule le ratio de liquidité générale.

    :param current_assets: Actifs à court terme de l'entreprise.
    :param current_liabilities: Passifs à court terme de l'entreprise.
    :return: Ratio de liquidité générale.
    """
    if current_liabilities == 0:
        raise ValueError("Les passifs à court terme ne peuvent pas être nuls.")
    return current_assets / current_liabilities


def calculate_debt_to_equity_ratio(total_debt: float, total_equity: float) -> float:
    """
    Calcule le ratio d'endettement.

    :param total_debt: Dette totale de l'entreprise.
    :param total_equity: Capitaux propres totaux de l'entreprise.
    :return: Ratio d'endettement.
    """
    if total_equity == 0:
        raise ValueError("Les capitaux propres totaux ne peuvent pas être nuls.")
    return total_debt / total_equity


def calculate_return_on_equity(net_income: float, total_equity: float) -> float:
    """
    Calcule le rendement des capitaux propres (ROE).

    :param net_income: Revenu net de l'entreprise.
    :param total_equity: Capitaux propres totaux de l'entreprise.
    :return: Rendement des capitaux propres.
    """
    if total_equity == 0:
        raise ValueError("Les capitaux propres totaux ne peuvent pas être nuls.")
    return net_income / total_equity


# 2 Récupération de Données Financières en Temps Réel


def get_stock_data(ticker: str, period: str = "1mo") -> pd.DataFrame:
    """
    Récupère les données boursières pour une entreprise donnée.

    :param ticker: Symbole boursier de l'entreprise (par exemple, 'AAPL' pour Apple).
    :param period: Période des données à récupérer (par exemple, '1mo' pour un mois).
    :return: DataFrame contenant les données boursières.
    """
    stock = yf.Ticker(ticker)
    data = stock.history(period=period)
    return data


# 3 3. Visualisation des Données avec des Graphiques en Chandeliers


def plot_candlestick_chart(data: pd.DataFrame, title: str = "Graphique en Chandeliers") -> None:
    """
    Génère un graphique en chandeliers basé sur les données fournies.

    :param data: DataFrame contenant les colonnes 'Open', 'High', 'Low', 'Close'.
    :param title: Titre du graphique.
    """
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=data.index,
                open=data["Open"],
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
            )
        ]
    )
    fig.update_layout(title=title, yaxis_title="Prix", xaxis_rangeslider_visible=False)
    fig.show()


def convert_currency(value: float, unit: str) -> float:
    """
    Convertit une valeur monétaire en millions de dollars.

    Args:
        value: la valeur brute (ex: 1.2)
        unit: unité ('B', 'M', 'million', 'billion')

    Returns:
        Valeur normalisée en millions de dollars
    """
    unit = unit.lower()
    if unit in ["b", "billion"]:
        return value * 1000
    elif unit in ["m", "million"]:
        return value
    return value  # fallback sans conversion

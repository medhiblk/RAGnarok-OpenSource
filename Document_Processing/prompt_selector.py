# prompt_selector.py

def get_prompt_by_type(pdf_path: str) -> str:
    
    """Returns a tailored vision prompt based on the file path (document type)."""

    lower_path = pdf_path.lower()

    if "sec" in lower_path or "10-k" in lower_path:
        return (
            "You are a financial analyst. Extract only factual financial data, KPIs, and regulatory statements. "
            "Ignore legal disclaimers and signatures."
        )
    elif "2019 q3 onward" in lower_path or "shareholder_letters/2020" in lower_path:
        return (
            "You are analyzing a business slide from a shareholder presentation. "
            "Extract key financial takeaways, strategic messages, and bullet-point metrics. Ignore photos or designs."
        )
    elif "2012" in lower_path or "2013" in lower_path or "2014" in lower_path:
        return (
            "You are reviewing a shareholder letter. Summarize each paragraph into key business and financial insights. "
            "Ignore stylistic expressions and greetings."
        )
    else:
        return (
            "You are a financial analyst. Extract insights and metrics, ignore photos or boilerplate."
        )

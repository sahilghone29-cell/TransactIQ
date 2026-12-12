"""
TransactIQ — AI-Powered Credit Card Fraud Detection and Transaction Intelligence Platform
Case Study No. 187 | B.Tech CSE (Semester III) | Machine Learning Fundamentals

Obsidian SaaS UI/UX built on top of the pre-trained Scikit-Learn pipeline
(models/fraud_detection_pipeline.pkl), synthetic dataset (dataset/transactions.csv),
and genuine persisted evaluation metrics (outputs/model_evaluation_results.json).
"""

from datetime import datetime
import html
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration, Paths & Obsidian Design Tokens
# ---------------------------------------------------------------------------
APP_VERSION = "v2.1.0"
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fraud_detection_pipeline.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "transactions.csv"
EVAL_RESULTS_PATH = BASE_DIR / "outputs" / "model_evaluation_results.json"

COLORS = {
    "bg_sidebar": "#060709",
    "bg_primary": "#0A0B0E",
    "bg_card": "#111217",
    "bg_elevated": "#181A22",
    "border": "#23252F",
    "accent_indigo": "#5B5CEB",
    "accent_violet": "#7C3AED",
    "accent_blue": "#3B82F6",
    "accent_cyan": "#38BDF8",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "text": "#F4F5F7",
    "muted": "#8E929E",
}

EXPECTED_FEATURES = [
    "transaction_amount_inr",
    "transaction_category",
    "transaction_hour",
    "day_of_week",
    "city",
    "payment_channel",
    "distance_from_home_km",
    "transactions_last_24h",
    "average_spend_last_30d_inr",
    "international_transaction",
    "card_present",
]

CATEGORIES = [
    "Dining",
    "Electronics",
    "Entertainment",
    "Fuel",
    "Groceries",
    "Healthcare",
    "Shopping",
    "Travel",
    "Utilities",
]

CITIES = [
    "Ahmedabad",
    "Bengaluru",
    "Chennai",
    "Delhi",
    "Hyderabad",
    "Jaipur",
    "Kolkata",
    "Lucknow",
    "Mumbai",
    "Navi Mumbai",
    "Pune",
    "Thane",
]

PAYMENT_CHANNELS = [
    "Contactless",
    "Mobile Banking",
    "Online",
    "POS",
]

DAY_OPTIONS = {
    "Monday (0)": 0,
    "Tuesday (1)": 1,
    "Wednesday (2)": 2,
    "Thursday (3)": 3,
    "Friday (4)": 4,
    "Saturday (5)": 5,
    "Sunday (6)": 6,
}

DAY_SHORT = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}

NAV_PAGES = [
    "Overview",
    "Fraud Detection",
    "Transaction Explorer",
    "Analytics",
    "Model Intelligence",
    "About TransactIQ",
]

DEFAULT_FORM_STATE = {
    "tx_amount": 1250.0,
    "tx_category": "Groceries",
    "tx_hour": 14,
    "tx_day_label": "Wednesday (2)",
    "tx_city": "Mumbai",
    "tx_channel": "POS",
    "tx_distance": 8.5,
    "tx_last_24h": 2,
    "tx_avg_spend": 1100.0,
    "tx_intl": "No",
    "tx_card_present": "Yes",
}

# Minimal Lucide-style inline SVGs
SVG_ICONS = {
    "brand": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>'
    ),
    "trend_up": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="#10B981" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>'
    ),
    "trend_down": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="#EF4444" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/></svg>'
    ),
    "activity": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="#3B82F6" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="2" y="5" width="20" height="14" rx="2"/><line x1="2" y1="10" x2="22" y2="10"/></svg>'
    ),
    "percent": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="#F59E0B" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
    ),
    "shield_check": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" '
        'fill="none" stroke="#10B981" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>'
    ),
    "alert_triangle": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" '
        'fill="none" stroke="#EF4444" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/></svg>'
    ),
    "card": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="2" y="5" width="20" height="14" rx="2"/><line x1="2" y1="10" x2="22" y2="10"/></svg>'
    ),
}

CATEGORY_STYLE = {
    "Shopping": ("#3B82F6", "rgba(59, 130, 246, 0.16)"),
    "Groceries": ("#10B981", "rgba(16, 185, 129, 0.16)"),
    "Electronics": ("#8B5CF6", "rgba(139, 92, 246, 0.16)"),
    "Fuel": ("#F59E0B", "rgba(245, 158, 11, 0.16)"),
    "Dining": ("#EC4899", "rgba(236, 72, 153, 0.16)"),
    "Travel": ("#06B6D4", "rgba(6, 182, 212, 0.16)"),
    "Healthcare": ("#14B8A6", "rgba(20, 184, 166, 0.16)"),
    "Entertainment": ("#A855F7", "rgba(168, 85, 247, 0.16)"),
    "Utilities": ("#64748B", "rgba(100, 116, 139, 0.20)"),
}


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load the synthetic Indian transaction dataset from CSV."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found at '{dataset_path}'.")
    return pd.read_csv(dataset_path)


@st.cache_resource(show_spinner=False)
def load_model(model_path: Path) -> Any:
    """Load the saved Scikit-Learn Joblib pipeline without retraining."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model file not found at '{model_path}'. "
            "Run 'python train_model.py' first to generate the pipeline."
        )
    pipeline = joblib.load(model_path)
    if not hasattr(pipeline, "predict"):
        raise TypeError("Loaded model artifact does not expose a valid 'predict' method.")
    return pipeline


@st.cache_data(show_spinner=False)
def load_evaluation_results(eval_path: Path) -> dict[str, Any] | None:
    """Load genuine persisted evaluation metrics JSON generated by train_model.py."""
    if not eval_path.exists():
        return None
    return json.loads(eval_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Formatting, KPIs & Prediction Helpers
# ---------------------------------------------------------------------------
def format_inr(amount: float) -> str:
    """Format a numeric amount in Indian Rupee comma grouping (e.g. ₹1,25,450.00)."""
    negative = amount < 0
    amount = abs(float(amount))
    whole, dec = f"{amount:.2f}".split(".")
    if len(whole) > 3:
        last_three = whole[-3:]
        remaining = whole[:-3]
        groups = []
        while len(remaining) > 2:
            groups.append(remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.append(remaining)
        formatted_whole = ",".join(reversed(groups)) + "," + last_three
    else:
        formatted_whole = whole
    sign = "-" if negative else ""
    return f"{sign}₹{formatted_whole}.{dec}"


def get_greeting() -> str:
    """Return a time-appropriate greeting based on local system time."""
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    if hour < 17:
        return "Good afternoon"
    return "Good evening"


def calculate_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core KPI metrics dynamically from the loaded dataset."""
    total = int(len(df))
    fraud = int((df["is_fraud"] == 1).sum())
    legit = int((df["is_fraud"] == 0).sum())
    fraud_rate = (fraud / total * 100.0) if total > 0 else 0.0
    avg_amount = float(df["transaction_amount_inr"].mean()) if total > 0 else 0.0
    return {
        "total": total,
        "legit": legit,
        "fraud": fraud,
        "fraud_rate": fraud_rate,
        "avg_amount": avg_amount,
    }


def validate_inputs(payload: dict[str, Any]) -> list[str]:
    """Validate user transaction inputs before running inference."""
    errors: list[str] = []

    amount = payload.get("transaction_amount_inr")
    if amount is None or not np.isfinite(amount) or amount <= 0:
        errors.append("Transaction Amount (₹) must be a finite number greater than 0.")

    hour = payload.get("transaction_hour")
    if hour is None or not isinstance(hour, (int, np.integer)) or not (0 <= int(hour) <= 23):
        errors.append("Transaction Hour must be an integer between 0 and 23.")

    day = payload.get("day_of_week")
    if day is None or not isinstance(day, (int, np.integer)) or not (0 <= int(day) <= 6):
        errors.append("Day of Week must be between 0 (Monday) and 6 (Sunday).")

    distance = payload.get("distance_from_home_km")
    if distance is None or not np.isfinite(distance) or distance < 0:
        errors.append("Distance From Home (KM) must be a finite non-negative number.")

    tx_24h = payload.get("transactions_last_24h")
    if tx_24h is None or not isinstance(tx_24h, (int, np.integer)) or int(tx_24h) < 0:
        errors.append("Transactions in Last 24 Hours must be a non-negative integer.")

    avg_spend = payload.get("average_spend_last_30d_inr")
    if avg_spend is None or not np.isfinite(avg_spend) or avg_spend < 0:
        errors.append("Average Spending in Last 30 Days (₹) must be a finite non-negative number.")

    if payload.get("transaction_category") not in CATEGORIES:
        errors.append("Selected Transaction Category is invalid.")
    if payload.get("city") not in CITIES:
        errors.append("Selected City is invalid.")
    if payload.get("payment_channel") not in PAYMENT_CHANNELS:
        errors.append("Selected Payment Channel is invalid.")
    if payload.get("international_transaction") not in (0, 1):
        errors.append("International Transaction flag must be 0 or 1.")
    if payload.get("card_present") not in (0, 1):
        errors.append("Card Present flag must be 0 or 1.")

    return errors


def process_prediction(model_pipeline: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Convert validated input into the exact 11-feature DataFrame and run prediction."""
    record = {
        "transaction_amount_inr": float(payload["transaction_amount_inr"]),
        "transaction_category": str(payload["transaction_category"]),
        "transaction_hour": int(payload["transaction_hour"]),
        "day_of_week": int(payload["day_of_week"]),
        "city": str(payload["city"]),
        "payment_channel": str(payload["payment_channel"]),
        "distance_from_home_km": float(payload["distance_from_home_km"]),
        "transactions_last_24h": int(payload["transactions_last_24h"]),
        "average_spend_last_30d_inr": float(payload["average_spend_last_30d_inr"]),
        "international_transaction": int(payload["international_transaction"]),
        "card_present": int(payload["card_present"]),
    }
    input_df = pd.DataFrame([record], columns=EXPECTED_FEATURES)
    prediction = int(model_pipeline.predict(input_df)[0])

    fraud_prob = None
    legit_prob = None
    if hasattr(model_pipeline, "predict_proba"):
        probs = model_pipeline.predict_proba(input_df)[0]
        legit_prob = float(probs[0])
        fraud_prob = float(probs[1])

    clf_step = (
        model_pipeline.named_steps.get("classifier")
        if hasattr(model_pipeline, "named_steps")
        else None
    )
    model_name = type(clf_step).__name__ if clf_step is not None else type(model_pipeline).__name__

    return {
        "prediction": prediction,
        "fraud_prob": fraud_prob,
        "legit_prob": legit_prob,
        "model_name": model_name,
        "payload": payload,
    }


def apply_plotly_theme(fig: go.Figure, height: int = 330) -> go.Figure:
    """Apply clean obsidian SaaS chart styling to Plotly figures."""
    fig.update_layout(
        height=height,
        margin=dict(l=14, r=14, t=42, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"], family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12),
        title=dict(font=dict(size=14, color=COLORS["text"]), x=0.01),
        legend=dict(
            bgcolor="rgba(17, 18, 23, 0.85)",
            bordercolor=COLORS["border"],
            borderwidth=1,
            font=dict(size=11, color=COLORS["muted"]),
        ),
        xaxis=dict(
            gridcolor="rgba(255, 255, 255, 0.06)",
            zerolinecolor="rgba(255, 255, 255, 0.10)",
            tickfont=dict(color=COLORS["muted"]),
            title_font=dict(color=COLORS["muted"]),
        ),
        yaxis=dict(
            gridcolor="rgba(255, 255, 255, 0.06)",
            zerolinecolor="rgba(255, 255, 255, 0.10)",
            tickfont=dict(color=COLORS["muted"]),
            title_font=dict(color=COLORS["muted"]),
        ),
    )
    return fig


def render_transaction_table_html(df_slice: pd.DataFrame, title: str) -> str:
    """Render a sleek obsidian transaction table matching the FlowFin reference design."""
    rows_html = []
    for _, row in df_slice.iterrows():
        cat = str(row["transaction_category"])
        fg, bg = CATEGORY_STYLE.get(cat, ("#3B82F6", "rgba(59, 130, 246, 0.16)"))
        is_fraud = int(row["is_fraud"]) == 1
        city = html.escape(str(row["city"]))
        channel = html.escape(str(row["payment_channel"]))
        tx_id = html.escape(str(row["transaction_id"]))
        day_txt = DAY_SHORT.get(int(row["day_of_week"]), str(row["day_of_week"]))
        hour_txt = f"{int(row['transaction_hour']):02d}:00 &bull; {day_txt}"
        amount_str = format_inr(float(row["transaction_amount_inr"]))

        if is_fraud:
            status_badge = '<span class="tq-status-pill tq-status-flagged">Flagged (1)</span>'
            amt_color = COLORS["danger"]
            amt_prefix = "-"
        else:
            status_badge = '<span class="tq-status-pill tq-status-legit">Legitimate</span>'
            amt_color = COLORS["success"]
            amt_prefix = ""

        cat_initial = html.escape(cat[:2].upper())
        rows_html.append(
            f'<tr>'
            f'<td><div class="tq-tx-cell">'
            f'<div class="tq-tx-icon" style="background:{bg}; color:{fg}; border:1px solid {fg}33;">{cat_initial}</div>'
            f'<div><div class="tq-tx-title">{html.escape(cat)} &bull; {city}</div>'
            f'<div class="tq-tx-sub">ID: {tx_id}</div></div>'
            f'</div></td>'
            f'<td><span class="tq-cat-pill">{html.escape(cat)}</span></td>'
            f'<td class="tq-td-muted">{channel}</td>'
            f'<td class="tq-td-muted">{hour_txt}</td>'
            f'<td>{status_badge}</td>'
            f'<td class="tq-td-amt" style="color:{amt_color};">{amt_prefix}{amount_str}</td>'
            f'</tr>'
        )

    body = "".join(rows_html) if rows_html else (
        '<tr><td colspan="6" style="text-align:center; padding:1.5rem; color:#8E929E;">No transactions match current filters.</td></tr>'
    )
    return (
        f'<div class="tq-table-card">'
        f'<div class="tq-table-header">{html.escape(title)}</div>'
        f'<div class="tq-table-wrap">'
        f'<table class="tq-table">'
        f'<thead><tr><th>Transaction</th><th>Category</th><th>Channel</th><th>Time</th><th>Status</th><th style="text-align:right;">Amount (INR)</th></tr></thead>'
        f'<tbody>{body}</tbody>'
        f'</table></div></div>'
    )


# ---------------------------------------------------------------------------
# Session State Management
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize navigation, global search, form defaults, and prediction persistence."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None
    if "explorer_search" not in st.session_state:
        st.session_state["explorer_search"] = ""
    if "global_search_input" not in st.session_state:
        st.session_state["global_search_input"] = ""
    for key, value in DEFAULT_FORM_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_fraud_form() -> None:
    """Reset transaction form inputs to defaults and clear the displayed prediction."""
    for key, value in DEFAULT_FORM_STATE.items():
        st.session_state[key] = value
    st.session_state["last_prediction"] = None


def load_sample_case(case_type: str) -> None:
    """Populate transaction form with a representative legitimate or fraud-risk scenario."""
    if case_type == "legitimate":
        st.session_state["tx_amount"] = 880.50
        st.session_state["tx_category"] = "Groceries"
        st.session_state["tx_hour"] = 14
        st.session_state["tx_day_label"] = "Wednesday (2)"
        st.session_state["tx_city"] = "Mumbai"
        st.session_state["tx_channel"] = "POS"
        st.session_state["tx_distance"] = 6.5
        st.session_state["tx_last_24h"] = 2
        st.session_state["tx_avg_spend"] = 1200.00
        st.session_state["tx_intl"] = "No"
        st.session_state["tx_card_present"] = "Yes"
    elif case_type == "fraud":
        st.session_state["tx_amount"] = 12500.00
        st.session_state["tx_category"] = "Electronics"
        st.session_state["tx_hour"] = 2
        st.session_state["tx_day_label"] = "Saturday (5)"
        st.session_state["tx_city"] = "Pune"
        st.session_state["tx_channel"] = "Online"
        st.session_state["tx_distance"] = 48.0
        st.session_state["tx_last_24h"] = 6
        st.session_state["tx_avg_spend"] = 850.00
        st.session_state["tx_intl"] = "Yes"
        st.session_state["tx_card_present"] = "No"


# ---------------------------------------------------------------------------
# Styling & Shell Components
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Inject FlowFin-inspired obsidian dark SaaS CSS across the entire application."""
    st.markdown(
        f"""
        <style>
            :root {{
                color-scheme: dark;
                --tq-bg-sidebar: {COLORS["bg_sidebar"]};
                --tq-bg-primary: {COLORS["bg_primary"]};
                --tq-bg-card: {COLORS["bg_card"]};
                --tq-bg-elevated: {COLORS["bg_elevated"]};
                --tq-border: {COLORS["border"]};
                --tq-indigo: {COLORS["accent_indigo"]};
                --tq-violet: {COLORS["accent_violet"]};
                --tq-blue: {COLORS["accent_blue"]};
                --tq-success: {COLORS["success"]};
                --tq-warning: {COLORS["warning"]};
                --tq-danger: {COLORS["danger"]};
                --tq-text: {COLORS["text"]};
                --tq-muted: {COLORS["muted"]};
            }}

            .stApp {{
                background-color: var(--tq-bg-primary);
                color: var(--tq-text);
                font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            }}

            header[data-testid="stHeader"] {{
                background-color: transparent;
                border-bottom: none;
            }}

            section[data-testid="stSidebar"] {{
                background-color: var(--tq-bg-sidebar);
                border-right: 1px solid var(--tq-border);
            }}

            .block-container {{
                padding-top: 3.2rem;
                padding-bottom: 2.5rem;
                max-width: 1380px;
            }}

            /* Sidebar Brand Header */
            .tq-brand-row {{
                display: flex;
                align-items: center;
                gap: 0.65rem;
                padding: 0.25rem 0.2rem 0.9rem 0.2rem;
            }}
            .tq-brand-badge {{
                width: 32px;
                height: 32px;
                border-radius: 9px;
                background: linear-gradient(135deg, var(--tq-blue) 0%, var(--tq-violet) 100%);
                display: flex;
                align-items: center;
                justify-content: center;
                box-shadow: 0 4px 12px rgba(91, 92, 235, 0.35);
            }}
            .tq-wordmark {{
                font-size: 1.18rem;
                font-weight: 750;
                letter-spacing: -0.02em;
                color: #FFFFFF;
                line-height: 1.1;
            }}
            .tq-tagline {{
                font-size: 0.70rem;
                color: var(--tq-muted);
                margin-top: 2px;
            }}

            /* Sidebar Nav Buttons — White Active Pill matching FlowFin Reference */
            section[data-testid="stSidebar"] .stButton > button {{
                border-radius: 10px;
                border: 1px solid transparent;
                background-color: transparent;
                color: #9CA3AF;
                font-weight: 500;
                font-size: 0.90rem;
                text-align: left;
                justify-content: flex-start;
                padding: 0.56rem 0.9rem;
                transition: all 0.16s ease;
            }}
            section[data-testid="stSidebar"] .stButton > button:hover {{
                background-color: #14161D;
                color: #FFFFFF;
                border-color: #23252F;
            }}
            section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
                background-color: #FFFFFF;
                color: #090A0D;
                font-weight: 650;
                border-color: #FFFFFF;
                box-shadow: 0 4px 14px rgba(255, 255, 255, 0.12);
            }}
            section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
                background-color: #F3F4F6;
                color: #090A0D;
            }}

            /* Bottom Sidebar Gradient Feature Card */
            .tq-promo-card {{
                background: linear-gradient(135deg, #3B82F6 0%, #6D28D9 100%);
                border-radius: 14px;
                padding: 1rem;
                color: #FFFFFF;
                margin-top: 0.5rem;
                margin-bottom: 0.65rem;
                box-shadow: 0 10px 24px rgba(59, 130, 246, 0.22);
            }}
            .tq-promo-title {{
                font-size: 0.92rem;
                font-weight: 700;
                margin: 0 0 0.25rem 0;
            }}
            .tq-promo-desc {{
                font-size: 0.76rem;
                color: rgba(255, 255, 255, 0.86);
                line-height: 1.38;
                margin: 0;
            }}

            /* Status Box in Sidebar */
            .tq-status-box {{
                background-color: var(--tq-bg-card);
                border: 1px solid var(--tq-border);
                border-radius: 12px;
                padding: 0.75rem 0.85rem;
                font-size: 0.75rem;
                color: var(--tq-muted);
                margin-top: 0.5rem;
            }}
            .tq-dot-ok {{
                display: inline-block;
                width: 7px;
                height: 7px;
                border-radius: 50%;
                background-color: var(--tq-success);
                margin-right: 6px;
            }}
            .tq-dot-err {{
                display: inline-block;
                width: 7px;
                height: 7px;
                border-radius: 50%;
                background-color: var(--tq-danger);
                margin-right: 6px;
            }}

            /* Top Utility Row & Page Header */
            .tq-top-actions {{
                display: flex;
                justify-content: flex-end;
                align-items: center;
                gap: 0.55rem;
                padding-top: 0.2rem;
            }}
            .tq-pill-chip {{
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                padding: 0.32rem 0.7rem;
                border-radius: 8px;
                background-color: var(--tq-bg-card);
                border: 1px solid var(--tq-border);
                color: var(--tq-muted);
                font-size: 0.76rem;
                font-weight: 500;
                white-space: nowrap;
            }}
            .tq-avatar {{
                width: 30px;
                height: 30px;
                border-radius: 50%;
                background-color: #1F222D;
                border: 1px solid #323646;
                color: #F4F5F7;
                font-size: 0.72rem;
                font-weight: 700;
                display: inline-flex;
                align-items: center;
                justify-content: center;
            }}

            .tq-page-head {{
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: flex-end;
                gap: 0.75rem;
                margin-bottom: 1.15rem;
                padding-bottom: 0.75rem;
                border-bottom: 1px solid var(--tq-border);
            }}
            .tq-greeting {{
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: var(--tq-accent_cyan);
                margin-bottom: 0.25rem;
            }}
            .tq-page-title {{
                font-size: 1.65rem;
                font-weight: 750;
                letter-spacing: -0.02em;
                color: #FFFFFF;
                margin: 0;
                line-height: 1.15;
            }}
            .tq-page-subtitle {{
                font-size: 0.88rem;
                color: var(--tq-muted);
                margin: 0.3rem 0 0 0;
            }}
            .tq-badge-proto {{
                padding: 0.32rem 0.72rem;
                border-radius: 8px;
                background-color: var(--tq-bg-card);
                border: 1px solid var(--tq-border);
                color: var(--tq-warning);
                font-size: 0.75rem;
                font-weight: 600;
                white-space: nowrap;
            }}

            /* Obsidian KPI Cards with Circular Tinted Icon Badges */
            .tq-kpi-card {{
                background-color: var(--tq-bg-card);
                border: 1px solid var(--tq-border);
                border-radius: 14px;
                padding: 1.05rem 1.15rem;
                display: flex;
                align-items: center;
                gap: 0.9rem;
                transition: border-color 0.18s ease, transform 0.18s ease;
            }}
            .tq-kpi-card:hover {{
                border-color: #373B4D;
                transform: translateY(-1px);
            }}
            .tq-kpi-icon {{
                width: 42px;
                height: 42px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                flex-shrink: 0;
            }}
            .tq-kpi-label {{
                font-size: 0.78rem;
                color: var(--tq-muted);
                font-weight: 500;
                margin-bottom: 0.2rem;
            }}
            .tq-kpi-value {{
                font-size: 1.48rem;
                font-weight: 750;
                line-height: 1.15;
                letter-spacing: -0.02em;
            }}
            .tq-kpi-sub {{
                font-size: 0.72rem;
                color: var(--tq-muted);
                margin-top: 0.22rem;
            }}

            /* Sleek Reference Transaction Table */
            .tq-table-card {{
                background-color: var(--tq-bg-card);
                border: 1px solid var(--tq-border);
                border-radius: 14px;
                overflow: hidden;
                margin-bottom: 1rem;
            }}
            .tq-table-header {{
                padding: 0.95rem 1.2rem;
                font-size: 0.96rem;
                font-weight: 650;
                color: #FFFFFF;
                border-bottom: 1px solid var(--tq-border);
            }}
            .tq-table-wrap {{
                width: 100%;
                overflow-x: auto;
            }}
            .tq-table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 0.85rem;
            }}
            .tq-table thead th {{
                text-align: left;
                padding: 0.72rem 1.15rem;
                color: var(--tq-muted);
                font-weight: 550;
                font-size: 0.76rem;
                border-bottom: 1px solid var(--tq-border);
                background-color: #0E0F14;
            }}
            .tq-table tbody td {{
                padding: 0.82rem 1.15rem;
                border-bottom: 1px solid #1A1C24;
                vertical-align: middle;
            }}
            .tq-table tbody tr:last-child td {{
                border-bottom: none;
            }}
            .tq-table tbody tr:hover {{
                background-color: #161820;
            }}
            .tq-tx-cell {{
                display: flex;
                align-items: center;
                gap: 0.75rem;
            }}
            .tq-tx-icon {{
                width: 34px;
                height: 34px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 0.72rem;
                font-weight: 700;
                flex-shrink: 0;
            }}
            .tq-tx-title {{
                color: #F4F5F7;
                font-weight: 600;
                font-size: 0.86rem;
            }}
            .tq-tx-sub {{
                color: var(--tq-muted);
                font-size: 0.73rem;
                margin-top: 1px;
            }}
            .tq-cat-pill {{
                display: inline-block;
                padding: 0.22rem 0.62rem;
                border-radius: 7px;
                background-color: #181A22;
                border: 1px solid #2A2D39;
                color: #D1D5DB;
                font-size: 0.75rem;
                font-weight: 500;
            }}
            .tq-td-muted {{
                color: #9CA3AF;
                font-size: 0.82rem;
            }}
            .tq-td-amt {{
                text-align: right;
                font-weight: 650;
                font-variant-numeric: tabular-nums;
                white-space: nowrap;
            }}
            .tq-status-pill {{
                display: inline-block;
                padding: 0.22rem 0.68rem;
                border-radius: 999px;
                font-size: 0.73rem;
                font-weight: 650;
                white-space: nowrap;
            }}
            .tq-status-legit {{
                background-color: #FFFFFF;
                color: #090A0D;
            }}
            .tq-status-flagged {{
                background-color: rgba(239, 68, 68, 0.16);
                color: #F87171;
                border: 1px solid rgba(239, 68, 68, 0.42);
            }}

            /* Panels, Results & Disclaimers */
            .tq-panel {{
                background-color: var(--tq-bg-card);
                border: 1px solid var(--tq-border);
                border-radius: 14px;
                padding: 1.1rem 1.25rem;
                margin-bottom: 1rem;
            }}
            .tq-panel-title {{
                font-size: 1rem;
                font-weight: 650;
                color: #FFFFFF;
                margin: 0 0 0.3rem 0;
            }}
            .tq-panel-desc {{
                font-size: 0.84rem;
                color: var(--tq-muted);
                margin: 0;
            }}
            .tq-result-legit {{
                background-color: rgba(16, 185, 129, 0.10);
                border: 1.5px solid var(--tq-success);
                border-radius: 14px;
                padding: 1.15rem 1.25rem;
            }}
            .tq-result-fraud {{
                background-color: rgba(239, 68, 68, 0.11);
                border: 1.5px solid var(--tq-danger);
                border-radius: 14px;
                padding: 1.15rem 1.25rem;
            }}
            .tq-result-head {{
                display: flex;
                align-items: center;
                gap: 0.6rem;
                font-size: 1.16rem;
                font-weight: 750;
                margin-bottom: 0.35rem;
            }}
            .tq-disclaimer {{
                background-color: rgba(245, 158, 11, 0.08);
                border: 1px solid rgba(245, 158, 11, 0.35);
                border-radius: 10px;
                padding: 0.85rem 1rem;
                color: #FDE68A;
                font-size: 0.84rem;
                margin-bottom: 1rem;
            }}
            .tq-footer {{
                margin-top: 2rem;
                padding-top: 1rem;
                border-top: 1px solid var(--tq-border);
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                gap: 0.5rem;
                font-size: 0.77rem;
                color: var(--tq-muted);
            }}

            /* Streamlit Native Containers Match Obsidian Surfaces */
            div[data-testid="stVerticalBlockBorderWrapper"] {{
                background-color: var(--tq-bg-card);
                border-color: var(--tq-border) !important;
                border-radius: 14px !important;
            }}

            @media (max-width: 900px) {{
                .block-container {{
                    padding-left: 0.9rem;
                    padding-right: 0.9rem;
                }}
                .tq-page-title {{
                    font-size: 1.35rem;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(model_pipeline: Any, model_err: str | None, df: pd.DataFrame | None) -> None:
    """Render obsidian sidebar with white active nav pill and bottom quick-launch card."""
    with st.sidebar:
        st.markdown(
            f'<div class="tq-brand-row">'
            f'<div class="tq-brand-badge">{SVG_ICONS["brand"]}</div>'
            f'<div><div class="tq-wordmark">TransactIQ</div>'
            f'<div class="tq-tagline">Intelligent Transactions. Smarter Security.</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        for page in NAV_PAGES:
            is_active = st.session_state["active_page"] == page
            if st.button(
                page,
                key=f"nav_{page}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = page
                st.rerun()

        st.write("")
        st.markdown(
            '<div class="tq-promo-card">'
            '<div class="tq-promo-title">AI Risk Scanner</div>'
            '<p class="tq-promo-desc">Evaluate any Indian card transaction in real time with Decision Tree ML.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("Analyse Transaction", key="sidebar_quick_scan", type="secondary", width="stretch"):
            st.session_state["active_page"] = "Fraud Detection"
            st.rerun()

        model_ok = model_pipeline is not None and model_err is None
        clf_step = (
            model_pipeline.named_steps.get("classifier")
            if model_ok and hasattr(model_pipeline, "named_steps")
            else None
        )
        clf_label = type(clf_step).__name__ if clf_step is not None else "Unavailable"
        model_dot = "tq-dot-ok" if model_ok else "tq-dot-err"
        model_status_text = f"Active ({clf_label})" if model_ok else "Unavailable"

        data_ok = df is not None
        data_dot = "tq-dot-ok" if data_ok else "tq-dot-err"
        data_status_text = f"Loaded ({len(df):,} rows)" if data_ok else "Missing CSV"

        st.markdown(
            f'<div class="tq-status-box">'
            f'<div style="margin-bottom:0.4rem;"><strong style="color:#F4F5F7;">Model Status:</strong><br/>'
            f'<span class="{model_dot}"></span>{model_status_text}</div>'
            f'<div style="margin-bottom:0.4rem;"><strong style="color:#F4F5F7;">Dataset Status:</strong><br/>'
            f'<span class="{data_dot}"></span>{data_status_text}</div>'
            f'<div style="margin-bottom:0.4rem;"><strong style="color:#F4F5F7;">Mode:</strong><br/>'
            f'<span style="color:#F59E0B;">Experimental Prototype</span></div>'
            f'<div><strong style="color:#F4F5F7;">Version:</strong> {APP_VERSION} &bull; India Edition</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_top_utility_bar() -> None:
    """Render minimal FlowFin-style global search bar and status chips."""
    col_search, col_spacer, col_meta = st.columns([2.2, 0.8, 1.5])
    with col_search:
        query = st.text_input(
            "Global Search",
            placeholder="Search transactions by ID, city, or category...",
            label_visibility="collapsed",
            key="global_search_input",
        )
        if query.strip() and query.strip() != st.session_state.get("explorer_search", ""):
            st.session_state["explorer_search"] = query.strip()
            st.session_state["active_page"] = "Transaction Explorer"
            st.rerun()
    with col_meta:
        st.markdown(
            '<div class="tq-top-actions">'
            '<span class="tq-pill-chip">Case Study 187</span>'
            '<span class="tq-pill-chip">Synthetic Data</span>'
            '<span class="tq-avatar">TQ</span>'
            '</div>',
            unsafe_allow_html=True,
        )


def render_page_header(title: str, subtitle: str, greeting: str | None = None) -> None:
    """Render clean obsidian page header."""
    greeting_html = f'<div class="tq-greeting">{greeting}</div>' if greeting else ""
    st.markdown(
        f'<div class="tq-page-head">'
        f'<div>{greeting_html}<h1 class="tq-page-title">{title}</h1><p class="tq-page-subtitle">{subtitle}</p></div>'
        f'<div class="tq-badge-proto">Experimental Academic Prototype</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str, icon_svg: str, icon_bg: str, value_color: str) -> str:
    """Build FlowFin-style circular-icon KPI card HTML."""
    return (
        f'<div class="tq-kpi-card">'
        f'<div class="tq-kpi-icon" style="background:{icon_bg};">{icon_svg}</div>'
        f'<div>'
        f'<div class="tq-kpi-label">{label}</div>'
        f'<div class="tq-kpi-value" style="color:{value_color};">{value}</div>'
        f'<div class="tq-kpi-sub">{sub}</div>'
        f'</div></div>'
    )


def render_footer() -> None:
    """Render consistent TransactIQ footer."""
    st.markdown(
        '<div class="tq-footer">'
        '<div><strong style="color:#F4F5F7;">TransactIQ</strong> &bull; Intelligent Transactions. Smarter Security.</div>'
        '<div>AI-Powered Credit Card Fraud Detection Platform &bull; Case Study No. 187 (Synthetic Academic Dataset)</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Overview (Transaction Intelligence Dashboard)
# ---------------------------------------------------------------------------
def render_overview_page(df: pd.DataFrame) -> None:
    """Render KPI cards, 6 interactive Plotly charts, and recent dataset preview."""
    render_page_header(
        title="Transaction Intelligence Dashboard",
        subtitle="Monitor transaction patterns and analyse potential fraud using machine learning.",
        greeting=f"{get_greeting()} — TransactIQ Security Console",
    )

    kpis = calculate_kpis(df)
    k1, k2, k3, k4 = st.columns(4)
    cards = [
        (k1, "Total Transactions", f"{kpis['total']:,}", f"Avg: {format_inr(kpis['avg_amount'])}", SVG_ICONS["activity"], "rgba(59,130,246,0.16)", COLORS["accent_blue"]),
        (k2, "Legitimate Transactions", f"{kpis['legit']:,}", f"{100 - kpis['fraud_rate']:.1f}% of records", SVG_ICONS["trend_up"], "rgba(16,185,129,0.16)", COLORS["success"]),
        (k3, "Potentially Fraudulent", f"{kpis['fraud']:,}", "Ground-truth fraud (1)", SVG_ICONS["trend_down"], "rgba(239,68,68,0.16)", COLORS["danger"]),
        (k4, "Fraud Rate", f"{kpis['fraud_rate']:.2f}%", "19:1 class imbalance", SVG_ICONS["percent"], "rgba(245,158,11,0.16)", COLORS["warning"]),
    ]
    for col, label, value, sub, icon_svg, icon_bg, val_color in cards:
        with col:
            st.markdown(render_kpi_card(label, value, sub, icon_svg, icon_bg, val_color), unsafe_allow_html=True)

    st.write("")

    # Row 1 Charts: A. Transaction Distribution & B. Transaction Categories
    c1, c2 = st.columns([1.0, 1.35], gap="large")
    with c1:
        with st.container(border=True):
            dist_df = (
                df["is_fraud"]
                .value_counts()
                .rename(index={0: "Legitimate (0)", 1: "Potentially Fraudulent (1)"})
                .reset_index()
            )
            dist_df.columns = ["Class", "Count"]
            fig_dist = px.pie(
                dist_df,
                names="Class",
                values="Count",
                hole=0.60,
                title="A. Transaction Distribution",
                color="Class",
                color_discrete_map={
                    "Legitimate (0)": COLORS["success"],
                    "Potentially Fraudulent (1)": COLORS["danger"],
                },
            )
            fig_dist.update_traces(
                textposition="inside",
                textinfo="percent+value",
                textfont_size=12,
                insidetextorientation="horizontal",
            )
            fig_dist = apply_plotly_theme(fig_dist, 330)
            fig_dist.update_layout(
                legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
                margin=dict(l=16, r=16, t=42, b=36),
            )
            st.plotly_chart(fig_dist, width="stretch")

    with c2:
        with st.container(border=True):
            cat_df = df.groupby(["transaction_category", "is_fraud"]).size().reset_index(name="Count")
            cat_df["Status"] = cat_df["is_fraud"].map({0: "Legitimate", 1: "Fraudulent"})
            cat_order = df["transaction_category"].value_counts().index.tolist()
            fig_cat = px.bar(
                cat_df,
                x="transaction_category",
                y="Count",
                color="Status",
                barmode="stack",
                category_orders={"transaction_category": cat_order},
                title="B. Transaction Categories",
                labels={"transaction_category": "Merchant Category", "Count": "Transactions"},
                color_discrete_map={"Legitimate": COLORS["accent_blue"], "Fraudulent": COLORS["danger"]},
            )
            st.plotly_chart(apply_plotly_theme(fig_cat, 330), width="stretch")

    # Row 2 Charts: C. City-wise Transactions & D. Transaction Amount Distribution
    c3, c4 = st.columns([1.1, 1.1], gap="large")
    with c3:
        with st.container(border=True):
            city_df = df.groupby("city").size().reset_index(name="Transactions").sort_values("Transactions", ascending=True)
            fig_city = px.bar(
                city_df,
                x="Transactions",
                y="city",
                orientation="h",
                title="C. City-wise Transactions (Indian Cities)",
                labels={"city": "City", "Transactions": "Transaction Count"},
                color="Transactions",
                color_continuous_scale=[[0, "#1E293B"], [1, COLORS["accent_indigo"]]],
            )
            fig_city.update_layout(coloraxis_showscale=False)
            st.plotly_chart(apply_plotly_theme(fig_city, 350), width="stretch")

    with c4:
        with st.container(border=True):
            amt_df = df.copy()
            amt_df["Status"] = amt_df["is_fraud"].map({0: "Legitimate", 1: "Fraudulent"})
            fig_amt = px.histogram(
                amt_df,
                x="transaction_amount_inr",
                color="Status",
                nbins=35,
                barmode="overlay",
                opacity=0.78,
                title="D. Transaction Amount Distribution (INR)",
                labels={"transaction_amount_inr": "Transaction Amount (₹)", "count": "Frequency"},
                color_discrete_map={"Legitimate": COLORS["accent_cyan"], "Fraudulent": COLORS["danger"]},
            )
            st.plotly_chart(apply_plotly_theme(fig_amt, 350), width="stretch")

    # Row 3 Charts: E. Transaction Activity by Hour & F. Payment Channel Distribution
    c5, c6 = st.columns([1.3, 1.0], gap="large")
    with c5:
        with st.container(border=True):
            hour_df = (
                df.groupby("transaction_hour")
                .agg(Total=("is_fraud", "count"), Fraud=("is_fraud", "sum"))
                .reindex(range(24), fill_value=0)
                .reset_index()
            )
            fig_hour = go.Figure()
            fig_hour.add_trace(
                go.Scatter(
                    x=hour_df["transaction_hour"],
                    y=hour_df["Total"],
                    mode="lines+markers",
                    name="Total Transactions",
                    line=dict(color=COLORS["accent_indigo"], width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(91, 92, 235, 0.16)",
                )
            )
            fig_hour.add_trace(
                go.Bar(
                    x=hour_df["transaction_hour"],
                    y=hour_df["Fraud"],
                    name="Fraud Cases",
                    marker_color=COLORS["danger"],
                    opacity=0.85,
                )
            )
            fig_hour.update_layout(
                title="E. Transaction Activity by Hour (0–23)",
                xaxis_title="Hour of Day",
                yaxis_title="Transaction Count",
                xaxis=dict(dtick=2),
            )
            st.plotly_chart(apply_plotly_theme(fig_hour, 330), width="stretch")

    with c6:
        with st.container(border=True):
            ch_df = df.groupby(["payment_channel", "is_fraud"]).size().reset_index(name="Count")
            ch_df["Status"] = ch_df["is_fraud"].map({0: "Legitimate", 1: "Fraudulent"})
            fig_ch = px.bar(
                ch_df,
                x="payment_channel",
                y="Count",
                color="Status",
                barmode="group",
                title="F. Payment Channel Distribution",
                labels={"payment_channel": "Channel", "Count": "Transactions"},
                color_discrete_map={"Legitimate": COLORS["success"], "Fraudulent": COLORS["danger"]},
            )
            st.plotly_chart(apply_plotly_theme(fig_ch, 330), width="stretch")

    # Recent Dataset Sample Preview (FlowFin table style)
    st.markdown(
        render_transaction_table_html(df.head(6), "Sample Dataset Records (Synthetic CSV Preview)"),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 2: Fraud Detection (Analyse a Transaction)
# ---------------------------------------------------------------------------
def render_fraud_detection_page(model_pipeline: Any, model_err: str | None) -> None:
    """Render the interactive transaction risk analyzer using the saved Joblib pipeline."""
    render_page_header(
        title="Analyse a Transaction",
        subtitle="Enter transaction details to evaluate its potential fraud risk using our machine learning model.",
    )

    if model_err:
        st.error(f"Model Loading Error: {model_err}")

    col_form, col_result = st.columns([1.22, 1.0], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown("#### Transaction Parameters")
            st.caption("Complete the two-column form below or load a sample scenario to evaluate.")

            p_col1, p_col2, p_col3 = st.columns(3)
            with p_col1:
                st.button("Sample Legitimate", on_click=load_sample_case, args=("legitimate",), width="stretch")
            with p_col2:
                st.button("Sample Fraud-Risk", on_click=load_sample_case, args=("fraud",), width="stretch")
            with p_col3:
                st.button("Reset Form", on_click=reset_fraud_form, width="stretch")

            with st.form("transactiq_fraud_form"):
                f1, f2 = st.columns(2)
                with f1:
                    tx_amount = st.number_input(
                        "Transaction Amount (₹)",
                        min_value=1.0,
                        max_value=10000000.0,
                        step=50.0,
                        format="%.2f",
                        key="tx_amount",
                    )
                    tx_category = st.selectbox("Transaction Category", options=CATEGORIES, key="tx_category")
                    tx_hour = st.slider("Transaction Hour", min_value=0, max_value=23, key="tx_hour")
                    day_label = st.selectbox("Day of Week", options=list(DAY_OPTIONS.keys()), key="tx_day_label")
                    city = st.selectbox("City", options=CITIES, key="tx_city")
                    payment_channel = st.selectbox("Payment Channel", options=PAYMENT_CHANNELS, key="tx_channel")

                with f2:
                    distance_km = st.number_input(
                        "Distance From Home (KM)",
                        min_value=0.0,
                        max_value=5000.0,
                        step=0.5,
                        format="%.1f",
                        key="tx_distance",
                    )
                    tx_last_24h = st.number_input(
                        "Transactions in Last 24 Hours",
                        min_value=0,
                        max_value=100,
                        step=1,
                        key="tx_last_24h",
                    )
                    avg_spend = st.number_input(
                        "Average Spending in Last 30 Days (₹)",
                        min_value=0.0,
                        max_value=10000000.0,
                        step=50.0,
                        format="%.2f",
                        key="tx_avg_spend",
                    )
                    intl_choice = st.radio("International Transaction", options=["No", "Yes"], horizontal=True, key="tx_intl")
                    card_present_choice = st.radio("Card Present", options=["Yes", "No"], horizontal=True, key="tx_card_present")

                submitted = st.form_submit_button("ANALYSE TRANSACTION", type="primary", width="stretch")

        if submitted:
            payload = {
                "transaction_amount_inr": tx_amount,
                "transaction_category": tx_category,
                "transaction_hour": int(tx_hour),
                "day_of_week": int(DAY_OPTIONS[day_label]),
                "city": city,
                "payment_channel": payment_channel,
                "distance_from_home_km": distance_km,
                "transactions_last_24h": int(tx_last_24h),
                "average_spend_last_30d_inr": avg_spend,
                "international_transaction": 1 if intl_choice == "Yes" else 0,
                "card_present": 1 if card_present_choice == "Yes" else 0,
            }

            if model_pipeline is None:
                st.error("Prediction aborted: saved model pipeline could not be loaded.")
            else:
                errors = validate_inputs(payload)
                if errors:
                    for err in errors:
                        st.error(f"Validation Error: {err}")
                else:
                    try:
                        with st.spinner("Running classification pipeline..."):
                            st.session_state["last_prediction"] = process_prediction(model_pipeline, payload)
                    except Exception as exc:
                        st.error(f"Prediction Failed: {exc}")

    with col_result:
        st.markdown("#### Risk Assessment Output")
        result = st.session_state.get("last_prediction")

        if result is None:
            st.info(
                "Configure transaction attributes on the left and click **ANALYSE TRANSACTION** "
                "to classify the transaction with the saved Scikit-Learn pipeline."
            )
        else:
            pred = result["prediction"]
            fraud_prob = result["fraud_prob"]
            p_data = result["payload"]
            model_name = result["model_name"]
            display_model_name = "Decision Tree" if model_name == "DecisionTreeClassifier" else model_name

            if pred == 0:
                st.markdown(
                    f'<div class="tq-result-legit">'
                    f'<div class="tq-result-head" style="color:#10B981;">{SVG_ICONS["shield_check"]}<span>LEGITIMATE TRANSACTION</span></div>'
                    f'<p style="margin:0; color:#F4F5F7; font-size:0.90rem;">'
                    f'<strong>Status:</strong> Transaction classified as legitimate by the model (Class 0).</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="tq-result-fraud">'
                    f'<div class="tq-result-head" style="color:#EF4444;">{SVG_ICONS["alert_triangle"]}<span>POTENTIALLY FRAUDULENT TRANSACTION</span></div>'
                    f'<p style="margin:0; color:#F4F5F7; font-size:0.90rem;">'
                    f'<strong>Status:</strong> Transaction flagged as potentially suspicious by the model (Class 1).</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.write("")
            if fraud_prob is not None:
                m1, m2 = st.columns(2)
                with m1:
                    st.markdown(
                        f'<div class="tq-kpi-card" style="padding:0.9rem 1rem;">'
                        f'<div><div class="tq-kpi-label">Estimated Fraud Probability</div>'
                        f'<div class="tq-kpi-value" style="font-size:1.38rem; color:#F4F5F7;">{fraud_prob * 100:.2f}%</div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with m2:
                    st.markdown(
                        f'<div class="tq-kpi-card" style="padding:0.9rem 1rem;">'
                        f'<div><div class="tq-kpi-label">Model Used</div>'
                        f'<div class="tq-kpi-value" style="font-size:1.22rem; color:{COLORS["accent_cyan"]};">{html.escape(display_model_name)}</div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                st.write("")
                st.progress(min(max(fraud_prob, 0.0), 1.0))

            with st.container(border=True):
                st.markdown("**Evaluated Transaction Summary**")
                s1, s2 = st.columns(2)
                with s1:
                    st.write(f"**Amount:** {format_inr(p_data['transaction_amount_inr'])}")
                    st.write(f"**Category:** {p_data['transaction_category']}")
                    st.write(f"**City:** {p_data['city']}")
                with s2:
                    st.write(f"**Payment Channel:** {p_data['payment_channel']}")
                    st.write(f"**Transaction Hour:** {p_data['transaction_hour']:02d}:00")
                    st.write(f"**Prediction Class:** `{pred}`")

            st.markdown(
                '<div class="tq-disclaimer">'
                '<strong>Model Estimate Notice:</strong> This probability is a model estimate derived from '
                'a small synthetic dataset with balanced class weights, not a guaranteed real-world fraud '
                'probability. TransactIQ does not block transactions or guarantee financial protection.'
                '</div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page 3: Transaction Explorer (FlowFin Reference Layout)
# ---------------------------------------------------------------------------
def render_explorer_page(df: pd.DataFrame) -> None:
    """Render FlowFin-inspired searchable, filterable synthetic transaction explorer."""
    render_page_header(
        title="Transaction Explorer",
        subtitle="Inspect, search, filter, and sort records from the synthetic academic dataset.",
    )

    st.markdown(
        '<div class="tq-disclaimer">'
        '<strong>Synthetic Dataset Notice:</strong> Displaying the academic dataset '
        '(<code>dataset/transactions.csv</code>) — no real banking or personal customer information.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.3, 1.0, 1.0, 1.0])
        with f1:
            search_id = st.text_input(
                "Search transactions (ID, City, Category)...",
                value=st.session_state.get("explorer_search", ""),
                placeholder="e.g. IND000740 or Mumbai",
            )
            st.session_state["explorer_search"] = search_id
        with f2:
            sel_cats = st.multiselect("All Categories", options=sorted(df["transaction_category"].unique().tolist()))
        with f3:
            sel_cities = st.multiselect("All Cities", options=sorted(df["city"].unique().tolist()))
        with f4:
            fraud_filter = st.selectbox(
                "All Status",
                options=["All Transactions", "Legitimate (0)", "Potentially Fraudulent (1)"],
            )

        s1, s2, s3, s4 = st.columns([1.0, 1.3, 0.9, 0.9])
        with s1:
            sel_channels = st.multiselect("Payment Channels", options=sorted(df["payment_channel"].unique().tolist()))
        min_amt = float(df["transaction_amount_inr"].min())
        max_amt = float(df["transaction_amount_inr"].max())
        with s2:
            amt_range = st.slider(
                "Transaction Amount Range (₹)",
                min_value=min_amt,
                max_value=max_amt,
                value=(min_amt, max_amt),
            )
        with s3:
            sort_col = st.selectbox("Sort By", options=list(df.columns), index=1)
        with s4:
            sort_order = st.radio("Order", options=["Descending", "Ascending"], horizontal=True)

    filtered = df.copy()
    if search_id.strip():
        q = search_id.strip()
        mask = (
            filtered["transaction_id"].str.contains(q, case=False, na=False)
            | filtered["city"].str.contains(q, case=False, na=False)
            | filtered["transaction_category"].str.contains(q, case=False, na=False)
        )
        filtered = filtered[mask]
    if sel_cities:
        filtered = filtered[filtered["city"].isin(sel_cities)]
    if sel_cats:
        filtered = filtered[filtered["transaction_category"].isin(sel_cats)]
    if sel_channels:
        filtered = filtered[filtered["payment_channel"].isin(sel_channels)]
    if fraud_filter == "Legitimate (0)":
        filtered = filtered[filtered["is_fraud"] == 0]
    elif fraud_filter == "Potentially Fraudulent (1)":
        filtered = filtered[filtered["is_fraud"] == 1]

    filtered = filtered[
        (filtered["transaction_amount_inr"] >= amt_range[0])
        & (filtered["transaction_amount_inr"] <= amt_range[1])
    ].sort_values(by=sort_col, ascending=(sort_order == "Ascending"))

    # 3 KPI Cards matching the FlowFin Transactions layout
    k1, k2, k3 = st.columns(3)
    legit_sel = int((filtered["is_fraud"] == 0).sum())
    fraud_sel = int((filtered["is_fraud"] == 1).sum())
    vol_sel = float(filtered["transaction_amount_inr"].sum()) if len(filtered) else 0.0

    with k1:
        st.markdown(
            render_kpi_card(
                "Filtered Transactions",
                f"{len(filtered):,}",
                f"Legitimate: {legit_sel:,} of {len(df):,} total",
                SVG_ICONS["trend_up"],
                "rgba(16,185,129,0.16)",
                COLORS["success"],
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            render_kpi_card(
                "Fraudulent in Selection",
                f"{fraud_sel:,}",
                f"Rate: {(fraud_sel / len(filtered) * 100):.2f}%" if len(filtered) else "0.00%",
                SVG_ICONS["trend_down"],
                "rgba(239,68,68,0.16)",
                COLORS["danger"],
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            render_kpi_card(
                "Filtered Volume (INR)",
                format_inr(vol_sel),
                f"Avg Ticket: {format_inr(vol_sel / len(filtered))}" if len(filtered) else "₹0.00",
                SVG_ICONS["activity"],
                "rgba(59,130,246,0.16)",
                COLORS["accent_blue"],
            ),
            unsafe_allow_html=True,
        )

    st.write("")

    # Action bar: row count selector + real Export Filtered CSV download button
    act1, act2 = st.columns([2.5, 1.0])
    with act1:
        max_rows = st.selectbox("Styled Table Preview Rows", options=[10, 25, 50, 100], index=0)
    with act2:
        st.write("")
        st.download_button(
            label="Export Filtered CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="transactiq_filtered_transactions.csv",
            mime="text/csv",
            width="stretch",
        )

    st.markdown(
        render_transaction_table_html(filtered.head(max_rows), f"Matching Transactions (Showing {min(len(filtered), max_rows)} of {len(filtered):,})"),
        unsafe_allow_html=True,
    )

    with st.expander("Open Full Interactive Data Grid (All Columns & Native Sorting)"):
        display_df = filtered.copy()
        display_df["fraud_label"] = display_df["is_fraud"].map({0: "Legitimate (0)", 1: "Fraudulent (1)"})
        st.dataframe(display_df, width="stretch", height=420, hide_index=True)


# ---------------------------------------------------------------------------
# Page 4: Analytics (Transaction Analytics)
# ---------------------------------------------------------------------------
def render_analytics_page(df: pd.DataFrame) -> None:
    """Render deep-dive fraud distribution analytics computed from dataset/transactions.csv."""
    render_page_header(
        title="Transaction Analytics",
        subtitle="Explore fraud concentrations across Indian cities, merchant categories, channels, hours, and risk flags.",
    )

    with st.container(border=True):
        channel_scope = st.multiselect(
            "Filter Analytics by Payment Channel (leave empty for all channels)",
            options=sorted(df["payment_channel"].unique().tolist()),
        )

    sub_df = df[df["payment_channel"].isin(channel_scope)] if channel_scope else df.copy()
    if sub_df.empty:
        st.warning("No transactions match the selected channel filter.")
        return

    a1, a2 = st.columns(2, gap="large")
    with a1:
        with st.container(border=True):
            city_fraud = (
                sub_df.groupby("city")["is_fraud"]
                .agg(Total="count", Fraud="sum", Rate="mean")
                .reset_index()
            )
            city_fraud["Fraud Rate (%)"] = city_fraud["Rate"] * 100
            city_fraud = city_fraud.sort_values("Fraud Rate (%)", ascending=False)
            fig = px.bar(
                city_fraud,
                x="city",
                y="Fraud Rate (%)",
                hover_data=["Total", "Fraud"],
                title="Fraud Distribution by City",
                color="Fraud Rate (%)",
                color_continuous_scale=[[0, "#1E293B"], [1, COLORS["danger"]]],
            )
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(apply_plotly_theme(fig, 340), width="stretch")
            st.caption("Observed fraud rate (%) and case counts across Indian cities in the selected subset.")

    with a2:
        with st.container(border=True):
            cat_fraud = (
                sub_df.groupby("transaction_category")["is_fraud"]
                .agg(Total="count", Fraud="sum", Rate="mean")
                .reset_index()
            )
            cat_fraud["Fraud Rate (%)"] = cat_fraud["Rate"] * 100
            cat_fraud = cat_fraud.sort_values("Fraud Rate (%)", ascending=False)
            fig = px.bar(
                cat_fraud,
                x="transaction_category",
                y="Fraud Rate (%)",
                hover_data=["Total", "Fraud"],
                title="Fraud Distribution by Category",
                color="Fraud Rate (%)",
                color_continuous_scale=[[0, "#1E293B"], [1, COLORS["warning"]]],
            )
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(apply_plotly_theme(fig, 340), width="stretch")
            st.caption("Compares synthetic fraud incidence across all 9 merchant spending categories.")

    a3, a4 = st.columns(2, gap="large")
    with a3:
        with st.container(border=True):
            ch_fraud = (
                sub_df.groupby("payment_channel")["is_fraud"]
                .agg(Total="count", Fraud="sum", Rate="mean")
                .reset_index()
            )
            ch_fraud["Fraud Rate (%)"] = ch_fraud["Rate"] * 100
            ch_fraud = ch_fraud.sort_values("Fraud Rate (%)", ascending=False)
            fig = px.bar(
                ch_fraud,
                x="payment_channel",
                y="Fraud Rate (%)",
                hover_data=["Total", "Fraud"],
                title="Fraud Distribution by Payment Channel",
                color="payment_channel",
                color_discrete_sequence=[COLORS["danger"], COLORS["accent_indigo"], COLORS["accent_blue"], COLORS["success"]],
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(apply_plotly_theme(fig, 330), width="stretch")
            st.caption("Online transactions account for the highest fraud incidence compared with POS, Mobile Banking, and Contactless.")

    with a4:
        with st.container(border=True):
            hr_fraud = (
                sub_df.groupby("transaction_hour")["is_fraud"]
                .agg(Total="count", Fraud="sum", Rate="mean")
                .reindex(range(24), fill_value=0)
                .reset_index()
            )
            hr_fraud["Fraud Rate (%)"] = hr_fraud["Rate"] * 100
            fig = px.line(
                hr_fraud,
                x="transaction_hour",
                y="Fraud Rate (%)",
                markers=True,
                hover_data=["Total", "Fraud"],
                title="Fraud Rate (%) by Transaction Hour",
            )
            fig.update_traces(line=dict(color=COLORS["accent_indigo"], width=2.5), marker=dict(color=COLORS["danger"], size=7))
            fig.update_layout(xaxis=dict(dtick=2))
            st.plotly_chart(apply_plotly_theme(fig, 330), width="stretch")
            st.caption("Highlights hourly fluctuations in fraud rate across the 24-hour cycle.")

    a5, a6, a7 = st.columns([1.2, 0.9, 0.9], gap="large")
    with a5:
        with st.container(border=True):
            box_df = sub_df.copy()
            box_df["Class"] = box_df["is_fraud"].map({0: "Legitimate", 1: "Fraudulent"})
            fig = px.box(
                box_df,
                x="Class",
                y="transaction_amount_inr",
                color="Class",
                title="Transaction Amount Comparison (INR)",
                labels={"transaction_amount_inr": "Amount (₹)"},
                color_discrete_map={"Legitimate": COLORS["success"], "Fraudulent": COLORS["danger"]},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(apply_plotly_theme(fig, 320), width="stretch")
            st.caption("Compares rupee spend spread and outliers across legitimate vs. fraudulent records.")

    with a6:
        with st.container(border=True):
            intl_df = (
                sub_df.groupby("international_transaction")["is_fraud"]
                .agg(Total="count", Fraud="sum", Rate="mean")
                .reset_index()
            )
            intl_df["Type"] = intl_df["international_transaction"].map({0: "Domestic", 1: "International"})
            intl_df["Fraud Rate (%)"] = intl_df["Rate"] * 100
            fig = px.bar(
                intl_df,
                x="Type",
                y="Fraud Rate (%)",
                hover_data=["Total", "Fraud"],
                title="International Transaction Analysis",
                color="Type",
                color_discrete_map={"Domestic": COLORS["accent_blue"], "International": COLORS["danger"]},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(apply_plotly_theme(fig, 320), width="stretch")
            st.caption("International transactions show elevated fraud rates relative to domestic transactions.")

    with a7:
        with st.container(border=True):
            cp_df = (
                sub_df.groupby("card_present")["is_fraud"]
                .agg(Total="count", Fraud="sum", Rate="mean")
                .reset_index()
            )
            cp_df["Mode"] = cp_df["card_present"].map({0: "Card Not Present", 1: "Card Present"})
            cp_df["Fraud Rate (%)"] = cp_df["Rate"] * 100
            fig = px.bar(
                cp_df,
                x="Mode",
                y="Fraud Rate (%)",
                hover_data=["Total", "Fraud"],
                title="Card-Present vs Card-Not-Present",
                color="Mode",
                color_discrete_map={"Card Present": COLORS["success"], "Card Not Present": COLORS["warning"]},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(apply_plotly_theme(fig, 320), width="stretch")
            st.caption("Card-not-present transactions exhibit higher fraud incidence than physical card-present usage.")

    with st.container(border=True):
        corr_cols = [
            "transaction_amount_inr",
            "transaction_hour",
            "day_of_week",
            "distance_from_home_km",
            "transactions_last_24h",
            "average_spend_last_30d_inr",
            "international_transaction",
            "card_present",
            "is_fraud",
        ]
        corr_mat = sub_df[corr_cols].corr(numeric_only=True).round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            color_continuous_scale=[[0, "#EF4444"], [0.5, "#111217"], [1, "#3B82F6"]],
            title="Numerical Feature Correlation Matrix (Including is_fraud)",
        )
        st.plotly_chart(apply_plotly_theme(fig_corr, 430), width="stretch")
        st.caption("Linear Pearson correlation among numerical transaction attributes and fraud label in the active subset.")


# ---------------------------------------------------------------------------
# Page 5: Model Intelligence
# ---------------------------------------------------------------------------
def render_model_intelligence_page(eval_results: dict[str, Any] | None) -> None:
    """Render ML performance comparison, confusion matrix, ROC curve, and feature importance."""
    render_page_header(
        title="Model Intelligence",
        subtitle="Genuine persisted evaluation benchmarks across Logistic Regression, Decision Tree, and Random Forest.",
    )

    if eval_results is None:
        st.warning(
            "Saved evaluation metrics (`outputs/model_evaluation_results.json`) were not found. "
            "Run `python train_model.py` to compute and persist model metrics."
        )
        return

    test_df = pd.DataFrame(eval_results["test_results"])
    cv_df = pd.DataFrame(eval_results["cv_results"])
    selected_model = eval_results.get("selected_model", "")
    split_info = eval_results.get("split_summary", {})

    sel_row = test_df[test_df["Algorithm"] == selected_model].iloc[0]
    pr_auc_str = f" &bull; PR-AUC: <strong>{sel_row['PR-AUC']:.4f}</strong>" if "PR-AUC" in sel_row else ""
    st.markdown(
        f'<div class="tq-panel" style="border-left: 4px solid {COLORS["accent_indigo"]};">'
        f'<div class="tq-panel-title">Selected Production Prototype Model: {selected_model} Classifier</div>'
        f'<p class="tq-panel-desc">'
        f"Verified from <code>outputs/model_evaluation_results.json</code> on {split_info.get('test_records', 200)} held-out test records "
        f"({split_info.get('test_legit', 190)} legitimate, {split_info.get('test_fraud', 10)} fraud) &bull; "
        f"Accuracy: <strong>{sel_row['Accuracy']:.4f}</strong> &bull; "
        f"Precision: <strong>{sel_row['Precision']:.4f}</strong> &bull; "
        f"Recall: <strong>{sel_row['Recall']:.4f}</strong> &bull; "
        f"F1-score: <strong>{sel_row['F1-score']:.4f}</strong> &bull; "
        f"ROC-AUC: <strong>{sel_row['ROC-AUC']:.4f}</strong>{pr_auc_str}"
        f"</p></div>",
        unsafe_allow_html=True,
    )

    # Full-width unclipped comparison tables
    display_cols = [c for c in ["Algorithm", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"] if c in test_df.columns]
    with st.container(border=True):
        tab_test, tab_cv, tab_gen = st.tabs([
            "Test Set Model Comparison (200 Records)",
            "5-Fold Stratified Cross-Validation (800 Training Records)",
            "Train vs. Test Generalization Audit",
        ])
        with tab_test:
            st.dataframe(test_df[display_cols].round(4), width="stretch", hide_index=True)
        with tab_cv:
            st.dataframe(cv_df.round(4), width="stretch", hide_index=True)
        with tab_gen:
            gen_cols = [c for c in ["Algorithm", "Train Accuracy", "Accuracy", "Train F1-score", "F1-score", "Train ROC-AUC", "ROC-AUC", "Train PR-AUC", "PR-AUC"] if c in test_df.columns]
            st.dataframe(test_df[gen_cols].round(4), width="stretch", hide_index=True)

    with st.container(border=True):
        melted = test_df[display_cols].melt(id_vars="Algorithm", var_name="Metric", value_name="Score")
        fig_comp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Algorithm",
            barmode="group",
            text_auto=".2f",
            title="Model Comparison Across Evaluation Metrics",
            color_discrete_sequence=[COLORS["accent_blue"], COLORS["accent_indigo"], COLORS["success"]],
        )
        fig_comp.update_layout(yaxis=dict(range=[0, 1.08]))
        st.plotly_chart(apply_plotly_theme(fig_comp, 360), width="stretch")

    m3, m4 = st.columns(2, gap="large")
    with m3:
        with st.container(border=True):
            algo_choice = st.selectbox(
                "Select Algorithm for Confusion Matrix",
                options=test_df["Algorithm"].tolist(),
                index=test_df["Algorithm"].tolist().index(selected_model) if selected_model in test_df["Algorithm"].tolist() else 0,
            )
            row = test_df[test_df["Algorithm"] == algo_choice].iloc[0]
            cm_matrix = np.array([[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]])
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_matrix,
                    x=["Predicted Legit (0)", "Predicted Fraud (1)"],
                    y=["Actual Legit (0)", "Actual Fraud (1)"],
                    text=cm_matrix,
                    texttemplate="<b>%{text}</b>",
                    textfont={"size": 16},
                    colorscale=[[0, "#14161F"], [1, COLORS["accent_indigo"]]],
                    showscale=False,
                )
            )
            fig_cm.update_layout(
                title=f"Confusion Matrix — {algo_choice}",
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(apply_plotly_theme(fig_cm, 355), width="stretch")

    with m4:
        with st.container(border=True):
            curve_tab_roc, curve_tab_pr = st.tabs(["ROC Curve (ROC-AUC)", "Precision-Recall Curve (PR-AUC)"])
            palette_map = {
                "Logistic Regression": COLORS["accent_blue"],
                "Decision Tree": COLORS["accent_cyan"],
                "Random Forest": COLORS["success"],
            }
            with curve_tab_roc:
                roc_curves = eval_results.get("roc_curves", {})
                fig_roc = go.Figure()
                for algo_name, roc_pts in roc_curves.items():
                    fig_roc.add_trace(
                        go.Scatter(
                            x=roc_pts["fpr"],
                            y=roc_pts["tpr"],
                            mode="lines",
                            name=f"{algo_name} (AUC = {roc_pts['roc_auc']:.4f})",
                            line=dict(color=palette_map.get(algo_name, COLORS["warning"]), width=2.5),
                        )
                    )
                fig_roc.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Random Baseline (AUC = 0.5000)",
                        line=dict(color=COLORS["muted"], dash="dash", width=1.5),
                    )
                )
                fig_roc.update_layout(
                    title="ROC Curve Comparison (Test Split)",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate (Recall)",
                )
                st.plotly_chart(apply_plotly_theme(fig_roc, 365), width="stretch")

            with curve_tab_pr:
                pr_curves = eval_results.get("pr_curves", {})
                fig_pr = go.Figure()
                for algo_name, pr_pts in pr_curves.items():
                    fig_pr.add_trace(
                        go.Scatter(
                            x=pr_pts["recall"],
                            y=pr_pts["precision"],
                            mode="lines",
                            name=f"{algo_name} (PR-AUC = {pr_pts['pr_auc']:.4f})",
                            line=dict(color=palette_map.get(algo_name, COLORS["warning"]), width=2.5),
                        )
                    )
                fig_pr.add_hline(
                    y=0.05,
                    line_dash="dash",
                    line_color=COLORS["muted"],
                    annotation_text="Baseline Fraud Rate (0.05)",
                )
                fig_pr.update_layout(
                    title="Precision-Recall Curve Comparison (Test Split)",
                    xaxis_title="Recall (Sensitivity)",
                    yaxis_title="Precision",
                    xaxis=dict(range=[0, 1.02]),
                    yaxis=dict(range=[0, 1.05]),
                )
                st.plotly_chart(apply_plotly_theme(fig_pr, 365), width="stretch")

    fi_data = eval_results.get("feature_importance", {})
    rf_fi = pd.DataFrame(fi_data.get("random_forest_gini", []))
    perm_fi = pd.DataFrame(fi_data.get("permutation_importance", []))

    fi1, fi2 = st.columns(2, gap="large")
    with fi1:
        if not rf_fi.empty:
            with st.container(border=True):
                rf_plot = rf_fi.sort_values("Importance", ascending=True)
                fig_rf = px.bar(
                    rf_plot,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title="Top Random Forest Feature Importances (Gini)",
                    color="Importance",
                    color_continuous_scale=[[0, "#1E293B"], [1, COLORS["accent_blue"]]],
                )
                fig_rf.update_layout(coloraxis_showscale=False)
                st.plotly_chart(apply_plotly_theme(fig_rf, 360), width="stretch")

    with fi2:
        if not perm_fi.empty:
            with st.container(border=True):
                perm_plot = perm_fi.sort_values("Mean ROC-AUC Drop", ascending=True)
                fig_perm = px.bar(
                    perm_plot,
                    x="Mean ROC-AUC Drop",
                    y="Feature",
                    orientation="h",
                    title=f"Permutation Importance — {selected_model} (Test ROC-AUC)",
                    color="Mean ROC-AUC Drop",
                    color_continuous_scale=[[0, "#1E293B"], [1, COLORS["accent_indigo"]]],
                )
                fig_perm.update_layout(coloraxis_showscale=False)
                st.plotly_chart(apply_plotly_theme(fig_perm, 360), width="stretch")

    dt_fi = pd.DataFrame(fi_data.get("decision_tree_gini", []))
    dt_rules = fi_data.get("decision_tree_rules", "")
    tree_img_path = BASE_DIR / "outputs" / "decision_tree_structure.png"

    if not dt_fi.empty or dt_rules or tree_img_path.exists():
        with st.container(border=True):
            st.markdown("**Decision Tree Structure, Native Split Importances & Rules**")
            dt_tabs = st.tabs(["Tree Structure Diagram", "Decision Tree Rules", "Decision Tree Split Importances"])
            with dt_tabs[0]:
                if tree_img_path.exists():
                    st.image(str(tree_img_path), width="stretch")
            with dt_tabs[1]:
                if dt_rules:
                    st.code(dt_rules, language="text")
            with dt_tabs[2]:
                if not dt_fi.empty:
                    fig_dt_fi = px.bar(
                        dt_fi.sort_values("Importance", ascending=True),
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        title="Decision Tree Native Gini Split Importances",
                        color="Importance",
                        color_continuous_scale=[[0, "#1E293B"], [1, COLORS["success"]]],
                    )
                    fig_dt_fi.update_layout(coloraxis_showscale=False)
                    st.plotly_chart(apply_plotly_theme(fig_dt_fi, 300), width="stretch")

    rationale = eval_results.get("selection_rationale", "")
    bin_review = eval_results.get("binary_preprocessing_review", "")
    with st.container(border=True):
        st.markdown("**Model Selection Rationale, Recall/Precision Trade-offs & Preprocessing Review**")
        if rationale:
            st.write(f"- **Selection Rationale:** {rationale}")
        if bin_review:
            st.write(f"- **Binary Feature Preprocessing Audit:** {bin_review}")
        st.write(
            "- **Recall vs. Precision:** Recall (`TP / (TP + FN)`) minimises missed fraud losses, while Precision "
            "(`TP / (TP + FP)`) controls false alarms. PR-AUC evaluates precision across recall thresholds under 5% prevalence.\n"
            "- **Experimental Scope:** Because the synthetic dataset has 1,000 records total and only 10 fraud records in the 200-record test split, "
            "evaluation scores exhibit natural small-sample variance and are strictly experimental."
        )


# ---------------------------------------------------------------------------
# Page 6: About TransactIQ
# ---------------------------------------------------------------------------
def render_about_page() -> None:
    """Render project metadata, technology stack, algorithms, and mandatory disclaimer."""
    render_page_header(
        title="About TransactIQ",
        subtitle="Intelligent Transactions. Smarter Security. — AI-Powered Credit Card Fraud Detection Platform",
    )

    st.markdown(
        '<div class="tq-panel">'
        '<div class="tq-panel-title">Platform Overview</div>'
        '<p class="tq-panel-desc" style="font-size:0.93rem; color:#F4F5F7;">'
        'TransactIQ is an academic Machine Learning project designed to demonstrate credit card fraud '
        'detection using supervised learning classification algorithms. It analyses transaction-related '
        'features and classifies transactions as legitimate or potentially fraudulent.'
        '</p></div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**Project Information**")
            st.markdown(
                "- **Project:** Indian Credit Card Fraud Detection System Using Machine Learning\n"
                "- **Case Study:** 187\n"
                "- **Course:** Machine Learning Fundamentals\n"
                "- **Programme:** B.Tech CSE (2025–29)\n"
                "- **Module:** Supervised Learning – Classification\n"
                "- **Dataset:** 1,000 synthetic Indian transaction records (950 legitimate, 50 fraudulent)"
            )

    with c2:
        with st.container(border=True):
            st.markdown("**Technologies & Machine Learning Algorithms**")
            st.markdown(
                "- **Technologies:** Python, Pandas, NumPy, Scikit-Learn, Plotly, Matplotlib, Seaborn, Joblib, Streamlit\n"
                "- **Algorithms:** Logistic Regression, Decision Tree, Random Forest\n"
                "- **Preprocessing:** Median/Mode Imputation, `StandardScaler`, `OneHotEncoder(handle_unknown='ignore')`\n"
                "- **Imbalance Handling:** `class_weight='balanced'` on stratified 80/20 splits"
            )

    st.markdown(
        '<div class="tq-disclaimer" style="font-size:0.93rem;">'
        '<strong>Important Academic Disclaimer:</strong><br/>'
        '"TransactIQ is an experimental academic fraud detection prototype built using synthetic transaction data. '
        'It is not a live banking security system and must not be used for actual financial decisions."'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    """Initialize configuration, load cached assets, and route to the active page."""
    st.set_page_config(
        page_title="TransactIQ | Intelligent Fraud Detection",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    init_session_state()

    df = None
    data_err = None
    try:
        df = load_dataset(DATASET_PATH)
    except Exception as exc:
        data_err = str(exc)

    model_pipeline = None
    model_err = None
    try:
        model_pipeline = load_model(MODEL_PATH)
    except Exception as exc:
        model_err = str(exc)

    eval_results = load_evaluation_results(EVAL_RESULTS_PATH)

    render_sidebar(model_pipeline, model_err, df)
    render_top_utility_bar()

    if data_err:
        st.error(f"Dataset Loading Error: {data_err}")

    active_page = st.session_state["active_page"]
    if active_page == "Overview" and df is not None:
        render_overview_page(df)
    elif active_page == "Fraud Detection":
        render_fraud_detection_page(model_pipeline, model_err)
    elif active_page == "Transaction Explorer" and df is not None:
        render_explorer_page(df)
    elif active_page == "Analytics" and df is not None:
        render_analytics_page(df)
    elif active_page == "Model Intelligence":
        render_model_intelligence_page(eval_results)
    elif active_page == "About TransactIQ":
        render_about_page()

    render_footer()


if __name__ == "__main__":
    main()

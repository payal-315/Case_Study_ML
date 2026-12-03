import os
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Smart Banking Risk", page_icon="🛡️", layout="wide")
TX_API = os.getenv("TRANSACTION_API_URL", "http://localhost:8000").rstrip("/")
ML_API = os.getenv("PREDICTION_API_URL", "http://localhost:8001").rstrip("/")
CLASSES = ["Normal", "Suspicious", "High Risk", "Fraudulent"]

st.markdown("""
<style>
  :root { color-scheme: light; }
  html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-size: 17px !important;
    color: #17243a !important;
  }
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: #f2f5fa !important;
    color: #17243a !important;
  }
  .block-container {
    width: 100% !important;
    max-width: 1600px !important;
    padding: 1.6rem clamp(1.25rem, 3vw, 3rem) 3rem !important;
  }
  h1, h2, h3, h4, h5, h6,
  [data-testid="stMarkdownContainer"] p,
  [data-testid="stCaptionContainer"], label,
  [data-testid="stWidgetLabel"] p {
    color: #17243a !important;
  }
  h1 { font-size: 2.15rem !important; line-height: 1.2 !important; }
  h2 { font-size: 1.65rem !important; line-height: 1.25 !important; }
  h3 { font-size: 1.35rem !important; line-height: 1.3 !important; }
  p, label, [data-testid="stCaptionContainer"] { font-size: 1rem !important; }
  .hero {
    padding: 1.45rem 1.7rem;
    border-radius: 18px;
    color: #ffffff !important;
    background: linear-gradient(115deg,#10203d,#23527d 72%,#167b80);
    margin-bottom: 1.25rem;
  }
  .hero h1 { color: #ffffff !important; margin: 0 0 .35rem; }
  .hero p { color: #e2edf9 !important; font-size: 1.05rem !important; margin-bottom: 0; }
  .disclaimer {
    color: #684300 !important;
    background: #fff2d4;
    border: 1px solid #f0d99f;
    padding: .9rem 1.1rem;
    border-radius: 10px;
    font-size: .98rem;
  }
  [data-testid="stMetric"] {
    background: #ffffff !important;
    padding: 1.05rem 1.1rem;
    border: 1px solid #d9e2ee;
    border-radius: 14px;
    min-height: 104px;
  }
  [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p,
  [data-testid="stMetricLabel"] div {
    color: #42536d !important;
    font-size: .98rem !important;
    font-weight: 650 !important;
  }
  [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
    color: #142b4a !important;
    font-size: 1.9rem !important;
    font-weight: 750 !important;
  }
  [data-testid="stSidebar"] {
    background: #e7edf6 !important;
    border-right: 1px solid #d4deeb;
  }
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
  [data-testid="stSidebar"] label,
  [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #24354e !important;
    font-size: 1rem !important;
  }
  [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
  [data-testid="stSidebar"] h3 { color: #122b4b !important; }
  [data-testid="stSidebar"] [data-testid="stCode"] code {
    color: #263a57 !important;
    background: #f7f9fc !important;
    font-size: .88rem !important;
  }
  [data-baseweb="input"] input, [data-baseweb="select"] *,
  [data-baseweb="textarea"] textarea {
    color: #182942 !important;
    font-size: 1rem !important;
  }
  [data-baseweb="input"], [data-baseweb="select"] > div,
  [data-baseweb="textarea"] {
    background: #ffffff !important;
    border-color: #aab8ca !important;
  }
  [data-testid="stCheckbox"] label, [data-testid="stSlider"] label {
    color: #263850 !important;
    font-size: 1rem !important;
  }
  .stButton button, [data-testid="stFormSubmitButton"] button {
    min-height: 2.65rem;
    font-size: 1rem !important;
    font-weight: 700 !important;
    border-radius: 9px;
  }
  [data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid #d6e0ec;
    border-radius: 10px;
    overflow: hidden;
  }
  [data-testid="stDataFrame"] * { font-size: .95rem !important; }
  [data-testid="stExpander"] summary p {
    color: #213650 !important;
    font-size: 1rem !important;
    font-weight: 650 !important;
  }
  @media (max-width: 760px) {
    .block-container { padding-inline: 1rem !important; }
    h1 { font-size: 1.8rem !important; }
  }
</style>
<div class="hero"><h1>🛡️ Smart Banking Risk</h1>
<p>Transaction monitoring and multiclass risk analysis</p></div>
<div class="disclaimer">Educational simulation. Predictions must not be used independently to block real financial transactions.</div>
""", unsafe_allow_html=True)

def api_get(url, params=None, timeout=20):
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()

@st.cache_data(ttl=20, show_spinner=False)
def load_transactions():
    first = api_get(f"{TX_API}/api/transactions", {"limit": 1000, "offset": 0}, timeout=45)
    rows = list(first.get("items", []))
    total = first.get("total", len(rows))
    for offset in range(1000, total, 1000):
        rows.extend(api_get(f"{TX_API}/api/transactions", {"limit": 1000, "offset": offset}, timeout=45).get("items", []))
    return pd.DataFrame(rows)

@st.cache_data(ttl=10, show_spinner=False)
def load_predictions():
    return api_get(f"{ML_API}/api/ml/predictions", {"limit": 250, "offset": 0}).get("items", [])

with st.sidebar:
    st.header("Controls")
    st.caption("Connected services")
    st.code(f"Transactions  {TX_API}\nPredictions   {ML_API}", language=None)
    if st.button("↻ Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    with st.expander("Generate sample data"):
        generation_count = st.number_input("Transactions to generate", 1, 20_000, 250, step=250)
        if st.button("Generate through API", type="primary", use_container_width=True):
            try:
                result = requests.post(f"{TX_API}/api/transactions/generate", json={"count": int(generation_count)}, timeout=180)
                result.raise_for_status()
                st.success(f"Added {result.json()['count']:,} transactions")
                st.cache_data.clear()
                st.rerun()
            except requests.RequestException as exc:
                st.error(f"Generation API unavailable: {exc}")

try:
    transactions = load_transactions()
    metrics = api_get(f"{ML_API}/api/ml/metrics")
    predictions = load_predictions()
    tx_health = api_get(f"{TX_API}/api/health")
    ml_health = api_get(f"{ML_API}/api/health")
except (requests.RequestException, ValueError) as exc:
    st.error(f"Could not load dashboard data. Confirm that both FastAPI services are running. Details: {exc}")
    st.stop()

if transactions.empty:
    st.info("No transactions are stored yet. Use **Generate sample data** in the sidebar or run `python -m ml.ingest --count 15000`.")
else:
    transactions["risk_category"] = transactions["risk_category"].fillna("Unknown")
    counts = transactions["risk_category"].value_counts()
    total = len(transactions)
    card_cols = st.columns(5)
    card_cols[0].metric("Transactions", f"{total:,}")
    for index, label in enumerate(CLASSES, start=1):
        card_cols[index].metric(label, f"{int(counts.get(label, 0)):,}")

    left, right = st.columns([1, 1.15])
    with left:
        st.subheader("Risk class distribution")
        risk_frame = counts.reindex(CLASSES, fill_value=0).rename_axis("risk_category").reset_index(name="count")
        fig = px.bar(risk_frame, x="risk_category", y="count", color="risk_category",
                     color_discrete_map={"Normal":"#2e9d78","Suspicious":"#e2ae38","High Risk":"#ee8136","Fraudulent":"#d84f63"})
        fig.update_layout(template="plotly_white", showlegend=False, font=dict(family="Arial, sans-serif", size=14, color="#26364d"),
                          margin=dict(l=8,r=8,t=12,b=8), height=360, xaxis_title="", yaxis_title="Transactions",
                          paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", hoverlabel=dict(font_size=14))
        fig.update_xaxes(tickfont=dict(size=13, color="#26364d"), gridcolor="#e8edf4")
        fig.update_yaxes(tickfont=dict(size=13, color="#26364d"), gridcolor="#e8edf4")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Transaction amount analysis")
        amounts = transactions.copy()
        amounts["transaction_amount"] = pd.to_numeric(amounts["transaction_amount"], errors="coerce")
        fig = px.box(amounts, x="risk_category", y="transaction_amount", color="risk_category", points=False,
                     color_discrete_map={"Normal":"#2e9d78","Suspicious":"#e2ae38","High Risk":"#ee8136","Fraudulent":"#d84f63"})
        fig.update_layout(template="plotly_white", showlegend=False, font=dict(family="Arial, sans-serif", size=14, color="#26364d"),
                          margin=dict(l=8,r=8,t=12,b=8), height=360, xaxis_title="", yaxis_title="Amount",
                          paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", hoverlabel=dict(font_size=14))
        fig.update_xaxes(tickfont=dict(size=13, color="#26364d"), gridcolor="#e8edf4")
        fig.update_yaxes(tickfont=dict(size=13, color="#26364d"), gridcolor="#e8edf4")
        st.plotly_chart(fig, use_container_width=True)

st.divider()
model_col, matrix_col = st.columns([.95, 1.2])
with model_col:
    st.subheader("Model evaluation")
    if metrics.get("status") != "ready":
        st.info("Model metrics are not available yet. Train a model with `python -m ml.train`.")
    else:
        st.caption(f"Selected model: **{metrics.get('model_name', 'Unknown')}** · Holdout: {metrics.get('test_samples', 0):,} records")
        a, b = st.columns(2)
        a.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
        b.metric("Macro F1", f"{metrics.get('macro_f1', 0):.1%}")
        a.metric("Fraudulent recall", f"{metrics.get('per_class', {}).get('Fraudulent', {}).get('recall', 0):.1%}")
        b.metric("ROC-AUC (OvR)", f"{metrics.get('roc_auc_ovr', 0) or 0:.3f}")
        st.caption(metrics.get("accuracy_note", "Accuracy alone can hide misses in rare classes."))
with matrix_col:
    st.subheader("Confusion matrix · holdout")
    if metrics.get("confusion_matrix"):
        labels = metrics.get("classes", CLASSES)
        matrix = metrics["confusion_matrix"]
        matrix_fig = go.Figure(go.Heatmap(z=matrix, x=labels, y=labels,
                                           colorscale=[[0,"#f4f8fd"],[0.5,"#c9d9eb"],[1,"#7fa6cf"]], text=matrix,
                                           texttemplate="%{text}", textfont=dict(size=15, color="#17304d"), showscale=False))
        matrix_fig.update_layout(template="plotly_white", height=360, font=dict(family="Arial, sans-serif", size=14, color="#26364d"),
                                 margin=dict(l=8,r=8,t=12,b=8), xaxis_title="Predicted", yaxis_title="Actual",
                                 paper_bgcolor="#ffffff", plot_bgcolor="#ffffff")
        st.plotly_chart(matrix_fig, use_container_width=True)
    elif metrics.get("status") != "ready":
        st.caption("Train a model to see the confusion matrix.")

with st.expander("Compare model candidates"):
    comparison = metrics.get("model_comparison", {})
    if comparison:
        comparison_df = pd.DataFrame(comparison).T.rename_axis("model").reset_index()
        st.dataframe(comparison_df, use_container_width=True, hide_index=True, row_height=42)
    else:
        st.caption("Candidate metrics appear after training.")

st.divider()
st.subheader("Score an individual transaction")
with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    amount = c1.number_input("Amount", min_value=1.0, max_value=10_000_000.0, value=8500.0, step=500.0)
    txn_type = c1.selectbox("Transaction type", ["UPI", "Debit Card", "Credit Card", "Net Banking", "Wallet"])
    account_age = c1.number_input("Account age (days)", min_value=0, max_value=20_000, value=120)
    hour = c1.slider("Hour", 0, 23, 14)
    international = c2.checkbox("International transaction")
    failed = c2.number_input("Failed attempts", min_value=0, max_value=20, value=0)
    trust = c2.slider("Device trust score", 0, 100, 80)
    txns_day = c2.number_input("Transactions in last 24h", min_value=0, max_value=500, value=3)
    mismatch = c3.checkbox("Location mismatch")
    previous_fraud = c3.number_input("Previous fraud count", min_value=0, max_value=100, value=0)
    velocity = c3.number_input("Transaction velocity", min_value=0.0, max_value=500.0, value=2.0)
    merchant = c3.selectbox("Merchant category", ["Retail", "Travel", "Electronics", "Grocery", "Dining", "Utilities", "Other"])
    channel = c3.selectbox("Channel", ["Mobile", "Web", "ATM", "Branch"])
    submit = st.form_submit_button("Predict risk", type="primary")
if submit:
    payload = {"transaction_amount": amount, "transaction_type": txn_type, "account_age_days": account_age,
        "transaction_hour": hour, "international_transaction": international, "failed_attempts": failed,
        "device_trust_score": trust, "transactions_last_24h": txns_day, "location_mismatch": mismatch,
        "previous_fraud_count": previous_fraud, "transaction_velocity": velocity,
        "merchant_category": merchant, "channel": channel}
    try:
        response = requests.post(f"{ML_API}/api/ml/predict", json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        st.success(f"Predicted class: **{result['predicted_class']}** · confidence {result['confidence']:.1%}")
        probability_df = pd.DataFrame({"Risk class": list(result["class_probabilities"]), "Probability": list(result["class_probabilities"].values())})
        st.bar_chart(probability_df.set_index("Risk class"))
    except requests.RequestException as exc:
        st.error(f"Prediction unavailable. Confirm that the model is trained and the API is running. Details: {exc}")

st.divider()
st.subheader("Prediction history")
if predictions:
    history_df = pd.DataFrame(predictions)
    history_df["created_at"] = pd.to_datetime(history_df["created_at"], errors="coerce")
    st.dataframe(history_df[["created_at", "transaction_id", "predicted_class", "confidence", "model_version"]],
                 use_container_width=True, hide_index=True, row_height=42)
else:
    st.caption("No predictions recorded yet.")

st.caption(f"Transaction service: {tx_health.get('status')} · Model service: {ml_health.get('status')} · Model loaded: {ml_health.get('model_loaded')}")

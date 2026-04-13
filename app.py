import json
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# Load models
lr_model = pickle.load(open("model_lr.pkl", "rb"))
xgb_model = pickle.load(open("model_xgb.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Load saved evaluation metrics if available
model_metrics = {}
if os.path.exists("model_metrics.json"):
    with open("model_metrics.json", "r") as metrics_file:
        model_metrics = json.load(metrics_file)

st.set_page_config(page_title="UPI Fraud Detection", layout="wide", page_icon="💳")

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.8em;
        text-align: center;
        font-weight: bold;
        color: #2c3e50;
    }
    .fraud-alert {
        background-color: #fee;
        padding: 15px;
        border-left: 5px solid red;
        border-radius: 5px;
    }
    .safe-alert {
        background-color: #e8f5e8;
        padding: 15px;
        border-left: 5px solid green;
        border-radius: 5px;
    }
    .info-box {
        padding: 15px;
        border-radius: 8px;
        background: #f7f9fc;
        border: 1px solid #dde4eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<h1 class="main-header">💳 Intelligent UPI Fraud Detection System</h1>', unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("## 🔒 Navigation")

if "current_page" not in st.session_state:
    st.session_state.current_page = "Transaction"

if st.sidebar.button("💸 Transaction", use_container_width=True, key="btn_transaction"):
    st.session_state.current_page = "Transaction"

if st.sidebar.button("📊 Dashboard", use_container_width=True, key="btn_dashboard"):
    st.session_state.current_page = "Dashboard"

if st.sidebar.button("📜 History", use_container_width=True, key="btn_history"):
    st.session_state.current_page = "History"

if st.sidebar.button("ℹ️ About This System", use_container_width=True, key="btn_about"):
    st.session_state.current_page = "About"

menu = st.session_state.current_page


def build_features(amount, hour, frequency, device_change, location_change):
    amount_log = np.log1p(amount)
    night_txn = 1 if hour < 6 or hour >= 22 else 0
    return np.array([[amount_log, hour, frequency, int(device_change), int(location_change), night_txn]])


if menu == "Transaction":
    st.subheader("💸 Real-Time UPI Transaction Analyzer")
    st.markdown(
        "🔍 Enter transaction details below to predict whether a UPI payment is likely fraudulent in real time."
    )

    left, right = st.columns(2)

    with left:
        st.markdown("### 👤 Payer Information")
        upi_id = st.text_input("📱 UPI ID", value="user@bank")
        merchant = st.text_input("🏪 Merchant / Payee Name", value="Online Store")
        amount = st.number_input("💰 Transaction Amount (₹)", min_value=0.0, value=250.0, step=10.0)
        transaction_hour = st.slider("🕐 Transaction Hour", 0, 23, value=14)

    with right:
        st.markdown("### ⚠️ Risk Indicators")
        frequency = st.slider(
            "📊 Transactions in past 24 hours", min_value=1, max_value=12, value=2, help="Higher frequency may indicate abnormal user behavior."
        )
        device_change = st.radio(
            "📱 New Device / App Change?", options=["❌ No", "✅ Yes"], index=0
        ) == "✅ Yes"
        location_change = st.radio(
            "🗺️ Unusual Location Change?", options=["❌ No", "✅ Yes"], index=0
        ) == "✅ Yes"
        description = st.text_area(
            "📝 Transaction Notes", value="Payment for groceries / utility bill"
        )

    if st.button("🔍 Check Fraud Now", use_container_width=True):
        features = build_features(amount, transaction_hour, frequency, device_change, location_change)
        features_scaled = scaler.transform(features)

        lr_pred = lr_model.predict(features_scaled)[0]
        lr_prob = lr_model.predict_proba(features_scaled)[0][1]

        xgb_pred = xgb_model.predict(features_scaled)[0]
        xgb_prob = xgb_model.predict_proba(features_scaled)[0][1]

        risk_score = int(xgb_prob * 100)
        night_txn = 1 if transaction_hour < 6 or transaction_hour >= 22 else 0

        st.markdown("---")
        st.markdown("## 🤖 Model Predictions")
        p1, p2 = st.columns(2)
        with p1:
            st.metric("⚡ XGBoost Verdict", "🚨 Fraud" if xgb_pred else "✅ Safe", delta=f"{xgb_prob:.2%}")
            st.metric("📈 Risk Score", f"{risk_score}%")
        with p2:
            st.metric("📊 Logistic Regression", "🚨 Fraud" if lr_pred else "✅ Safe", delta=f"{lr_prob:.2%}")
            st.metric("🕐 Transaction Hour", f"{transaction_hour}:00")

        if xgb_pred == 1:
            st.markdown('<div class="fraud-alert">🚨 ⛔ Fraudulent Transaction Warning: Verify all details and block if necessary.</div>', unsafe_allow_html=True)
            st.error("❌ **Recommendation:** Do NOT process this transaction until the payer and location are confirmed.")
        else:
            st.markdown('<div class="safe-alert">✅ ✓ Transaction Appears SAFE: You can proceed with the payment.</div>', unsafe_allow_html=True)
            st.success("✅ **Recommendation:** Continue only if transaction details match the expected payment.")

        st.markdown("---")
        st.markdown("## 📋 Transaction Details")
        detail_cols = st.columns(3)
        detail_cols[0].metric("💵 Amount (₹)", f"{amount:.2f}")
        detail_cols[1].metric("📊 Frequency", f"{frequency}x")
        detail_cols[2].metric("🌙 Night TXN", "Yes ✅" if night_txn else "No ❌")

        detail_cols2 = st.columns(3)
        detail_cols2[0].metric("📱 Device Change", "Yes ⚠️" if device_change else "No ✓")
        detail_cols2[1].metric("🗺️ Location Change", "Yes ⚠️" if location_change else "No ✓")
        detail_cols2[2].metric("🏪 Merchant", merchant)

        st.markdown("---")
        st.markdown("## 📊 Visual Summary")
        transaction_result = pd.DataFrame(
            {
                "score": [
                    min(amount / 500, 1.0) * 100,
                    frequency / 12 * 100,
                    int(device_change) * 100,
                    int(location_change) * 100,
                    night_txn * 100,
                ]
            },
            index=[
                "💵 Amount (normalized)",
                "📊 Frequency",
                "📱 Device Change",
                "🗺️ Location Change",
                "🌙 Night Transaction",
            ],
        )
        st.bar_chart(transaction_result)

        st.markdown("### 📈 Transaction Risk Breakdown")
        breakdown = pd.DataFrame(
            {
                "value": [
                    risk_score,
                    xgb_prob * 100,
                    lr_prob * 100,
                ]
            },
            index=["🎯 Risk Score", "⚡ XGBoost Confidence", "📊 LR Confidence"],
        )
        st.bar_chart(breakdown)

        saved_record = pd.DataFrame(
            [
                [
                    upi_id,
                    merchant,
                    amount,
                    transaction_hour,
                    frequency,
                    int(device_change),
                    int(location_change),
                    int(xgb_pred),
                    risk_score,
                    description,
                ]
            ],
            columns=[
                "upi_id",
                "merchant",
                "amount",
                "hour",
                "frequency",
                "device_change",
                "location_change",
                "fraud_prediction",
                "risk_score",
                "notes",
            ],
        )

        if os.path.exists("transactions.csv"):
            history_df = pd.read_csv("transactions.csv")
            history_df = pd.concat([history_df, saved_record], ignore_index=True)
        else:
            history_df = saved_record

        history_df.to_csv("transactions.csv", index=False)
        st.balloons()
        st.success("✅ Transaction saved to history successfully!")

elif menu == "Dashboard":
    st.subheader("📊 Fraud Detection Dashboard & Analytics")

    if os.path.exists("transactions.csv"):
        history_df = pd.read_csv("transactions.csv")
        total = len(history_df)
        fraud_count = int(history_df["fraud_prediction"].sum())
        fraud_rate = (fraud_count / total) * 100 if total > 0 else 0.0

        st.markdown("## 📈 Summary Metrics")
        m1, m2, m3 = st.columns(3)
        m1.metric("📊 Total Transactions", total, "transactions")
        m2.metric("🚨 Flagged Fraud", fraud_count, "cases")
        m3.metric("📉 Fraud Rate", f"{fraud_rate:.2f}%")

        st.markdown("---")
        st.markdown("## 🤖 Model Evaluation Metrics")
        if model_metrics:
            xgb_metrics = model_metrics.get("XGBoost", {})
            lr_metrics = model_metrics.get("Logistic Regression", {})
            col1, col2, col3 = st.columns(3)
            col1.metric("⚡ XGBoost Accuracy", f"{xgb_metrics.get('accuracy', 0):.2%}")
            col2.metric("🎯 XGBoost Precision", f"{xgb_metrics.get('precision', 0):.2%}")
            col3.metric("📊 XGBoost Recall", f"{xgb_metrics.get('recall', 0):.2%}")
            st.metric("✅ XGBoost F1 Score", f"{xgb_metrics.get('f1_score', 0):.2%}")
            st.markdown("---")
            st.markdown("### 📉 Baseline Metrics (Logistic Regression)")
            lr_col1, lr_col2, lr_col3 = st.columns(3)
            lr_col1.metric("📊 LR Accuracy", f"{lr_metrics.get('accuracy', 0):.2%}")
            lr_col2.metric("🎯 LR Precision", f"{lr_metrics.get('precision', 0):.2%}")
            lr_col3.metric("📈 LR Recall", f"{lr_metrics.get('recall', 0):.2%}")
            st.metric("✅ LR F1 Score", f"{lr_metrics.get('f1_score', 0):.2%}")
        else:
            st.warning("⚠️ Model evaluation metrics are not available. Run train_model.py first.")

        st.markdown("---")
        st.markdown("## 📊 Transaction Patterns & Analysis")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fraud_counts = history_df["fraud_prediction"].value_counts().reindex([0, 1], fill_value=0)
        fraud_counts.index = ["✅ Safe", "🚨 Fraud"]
        fraud_counts.plot(kind="pie", autopct="%1.1f%%", ax=ax1, startangle=90, colors=["#2ecc71", "#e74c3c"])
        ax1.set_ylabel("")
        st.pyplot(fig1)

        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.hist(history_df["amount"], bins=20, color="#5a92ff", edgecolor="black")
            ax2.set_title("💰 Transaction Amount Distribution", fontsize=12, fontweight="bold")
            ax2.set_xlabel("Amount (₹)")
            ax2.set_ylabel("Count")
            st.pyplot(fig2)

        with col_chart2:
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            ax3.hist(history_df["hour"], bins=24, range=(0, 23), color="#ff7f0e", edgecolor="black")
            ax3.set_title("🕐 Transactions by Hour", fontsize=12, fontweight="bold")
            ax3.set_xlabel("Hour of Day")
            ax3.set_ylabel("Count")
            st.pyplot(fig3)

        st.markdown("---")
        st.markdown("## ⚠️ Risk Factors Analysis")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### 📊 Frequency Distribution")
            st.bar_chart(history_df["frequency"].value_counts().sort_index())
        with c2:
            st.markdown("### 📱 Device Change Incidents")
            st.bar_chart(history_df["device_change"].value_counts())

    else:
        st.warning("⚠️ No transaction history found yet. Start analyzing transactions to populate this dashboard!")  

elif menu == "History":
    st.subheader("📜 Complete Transaction History & Records")

    if os.path.exists("transactions.csv"):
        history_df = pd.read_csv("transactions.csv")
        
        st.markdown("## 🔍 Filter & Search")
        filter_option = st.selectbox("🔎 Filter by status", ["📊 All", "✅ Safe", "🚨 Fraud"])

        if filter_option == "🚨 Fraud":
            history_df = history_df[history_df["fraud_prediction"] == 1]
        elif filter_option == "✅ Safe":
            history_df = history_df[history_df["fraud_prediction"] == 0]

        st.markdown(f"### 📋 Showing {len(history_df)} transaction(s)")
        st.dataframe(history_df, use_container_width=True)

        if st.button("⬇️ Download filtered history", use_container_width=True):
            history_df.to_csv("filtered_transactions.csv", index=False)
            st.success("✅ Filtered transaction history saved as filtered_transactions.csv")
    else:
        st.warning("⚠️ No transaction history saved yet. Analyze transactions to see history!")

elif menu == "About":
    st.subheader("ℹ️ About This Intelligent Fraud Detection System")
    
    st.markdown("---")
    st.markdown("## 🤖 System Overview")
    st.info(
        "This intelligent fraud detection system leverages machine learning to analyze UPI transactions "
        "in real-time, identifying fraudulent activities through pattern recognition and anomaly detection. "
        "The system combines multiple ML models to provide robust and reliable fraud predictions."
    )
    
    st.markdown("---")
    st.markdown("## 🎯 How It Works")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Feature Engineering")
        st.write(
            "The system analyzes 6 key transaction features:\n\n"
            "• **💵 Amount (Log)** - Transaction value normalized using logarithmic scaling\n"
            "• **⏰ Hour** - Time of transaction (0-23)\n"
            "• **📈 Transaction Freq** - User activity in past 24 hours (1-12)\n"
            "• **📱 Device Change** - Detection of new device usage\n"
            "• **🗺️ Location Change** - Unusual geographic location indicators\n"
            "• **🌙 Night TXN** - High-risk night transactions (10 PM - 6 AM)"
        )
    
    with col2:
        st.markdown("### 🔄 Processing Pipeline")
        st.write(
            "1. **📥 Input** - User enters transaction details\n"
            "2. **🔧 Preprocessing** - Features are normalized using StandardScaler\n"
            "3. **🤖 ML Models** - XGBoost & Logistic Regression predict fraud probability\n"
            "4. **📊 Analysis** - Risk score calculated from model predictions\n"
            "5. **⚠️ Alert** - High-risk transactions trigger fraud warnings\n"
            "6. **💾 Storage** - Transaction records saved for audit trail"
        )
    
    st.markdown("---")
    st.markdown("## 🧠 Machine Learning Models")
    
    tab1, tab2 = st.tabs(["⚡ Primary Model: XGBoost", "📊 Baseline: Logistic Regression"])
    
    with tab1:
        st.markdown("### ⚡ XGBoost (Extreme Gradient Boosting)")
        st.write(
            "**Why XGBoost?**\n"
            "• Superior performance on imbalanced datasets (fraud is rare)\n"
            "• Handles non-linear relationships between features\n"
            "• Feature importance ranking for interpretability\n"
            "• Fast inference for real-time predictions\n\n"
            "**Configuration:**\n"
            "• Scale POS Weight: Adjusted for class imbalance\n"
            "• Eval Metric: LogLoss for probabilistic output\n"
            "• Random State: 42 for reproducibility"
        )
    
    with tab2:
        st.markdown("### 📊 Logistic Regression")
        st.write(
            "**Purpose:**\n"
            "• Serves as baseline for model comparison\n"
            "• Interpretable linear relationships\n"
            "• Fast training and inference\n\n"
            "**Configuration:**\n"
            "• Class Weight: Balanced to handle imbalance\n"
            "• Max Iterations: 1000 for convergence\n"
            "• Score: Provides probability calibration reference"
        )
    
    st.markdown("---")
    st.markdown("## 📈 Model Performance Metrics")
    
    if model_metrics:
        xgb_m = model_metrics.get("XGBoost", {})
        lr_m = model_metrics.get("Logistic Regression", {})
        
        st.markdown("### ⚡ XGBoost Performance")
        xgb_col1, xgb_col2, xgb_col3, xgb_col4 = st.columns(4)
        xgb_col1.metric("✅ Accuracy", f"{xgb_m.get('accuracy', 0):.2%}", "Higher is better")
        xgb_col2.metric("🎯 Precision", f"{xgb_m.get('precision', 0):.2%}", "Fewer false alarms")
        xgb_col3.metric("📊 Recall", f"{xgb_m.get('recall', 0):.2%}", "Catches more frauds")
        xgb_col4.metric("⭐ F1 Score", f"{xgb_m.get('f1_score', 0):.2%}", "Balance metric")
        
        st.markdown("**ROC AUC:** " + f"`{xgb_m.get('roc_auc', 0):.4f}`" + " (Receiver Operating Characteristic Area Under Curve)")
        
        st.markdown("---")
        st.markdown("### 📊 Logistic Regression Performance (Baseline)")
        lr_col1, lr_col2, lr_col3, lr_col4 = st.columns(4)
        lr_col1.metric("✅ Accuracy", f"{lr_m.get('accuracy', 0):.2%}")
        lr_col2.metric("🎯 Precision", f"{lr_m.get('precision', 0):.2%}")
        lr_col3.metric("📊 Recall", f"{lr_m.get('recall', 0):.2%}")
        lr_col4.metric("⭐ F1 Score", f"{lr_m.get('f1_score', 0):.2%}")
        
        st.markdown("**ROC AUC:** " + f"`{lr_m.get('roc_auc', 0):.4f}`")
    else:
        st.warning("⚠️ Model metrics not available. Please run train_model.py first.")
    
    st.markdown("---")
    st.markdown("## 🎓 Understanding Metrics")
    
    metric_col1, metric_col2 = st.columns(2)
    
    with metric_col1:
        st.markdown("### Accuracy")
        st.write("Percentage of correct predictions (both fraud and non-fraud)")
        
        st.markdown("### Precision")
        st.write("Of all flagged frauds, how many were actually fraudulent? (Minimizes false alarms)")
    
    with metric_col2:
        st.markdown("### Recall")
        st.write("Of all actual frauds, how many did we catch? (Minimizes missed frauds)")
        
        st.markdown("### F1 Score")
        st.write("Harmonic mean of Precision and Recall (Overall balance)")
    
    st.markdown("---")
    st.markdown("## 🔐 Key Features & Benefits")
    
    feature_col1, feature_col2, feature_col3 = st.columns(3)
    
    with feature_col1:
        st.markdown("### ⚡ Real-time Detection")
        st.write("Instant fraud predictions on transaction submission")
    
    with feature_col2:
        st.markdown("### 📊 Multi-Model Approach")
        st.write("Ensemble predictions for robust decision making")
    
    with feature_col3:
        st.markdown("### 📈 Analytics Dashboard")
        st.write("Comprehensive fraud pattern visualization")
    
    st.markdown("---")
    st.markdown("## 💡 Best Practices")
    
    st.markdown(
        "✅ **DO:**\n"
        "• Review high-risk transactions before approval\n"
        "• Check device and location changes\n"
        "• Monitor unusual transaction frequencies\n\n"
        "❌ **DON'T:**\n"
        "• Rely solely on automated predictions\n"
        "• Ignore user behavior patterns\n"
        "• Skip verification for new devices/locations"
    )
    
    st.markdown("---")
    st.markdown("## 📚 Technology Stack")
    
    tech_col1, tech_col2, tech_col3 = st.columns(3)
    
    with tech_col1:
        st.markdown("**Backend & ML**")
        st.write("• Python 3.x\n• Scikit-learn\n• XGBoost\n• Pandas & NumPy")
    
    with tech_col2:
        st.markdown("**Frontend**")
        st.write("• Streamlit\n• HTML/CSS\n• Matplotlib\n• Interactive UI")
    
    with tech_col3:
        st.markdown("**Data & Storage**")
        st.write("• CSV Format\n• Pickle Models\n• JSON Metrics\n• Session State")

st.markdown("---")
st.markdown(
    "<div style='text-align: center; padding: 25px;  "
    "border-radius: 15px; margin-top: 30px;'>"
    "<h2 style='color: white; margin: 0;'>🚀 Intelligent UPI Fraud Detection System</h2>"
    "<p style='color: #e0e7ff; margin: 10px 0 5px 0; font-size: 14px;'>"
    "🔒 Real-time Machine Learning Powered Fraud Prevention</p>"
    "<p style='color: #c7d2fe; margin: 5px 0 15px 0; font-size: 12px;'>"
    "Detects Anomalies In: 💵 Amount | ⏰ Time | 📈 Frequency | 📱 Device | 🗺️ Location</p>"
    "<p style='color: #a5b4fc; margin: 0; font-size: 11px;'>"
    "© 2026 | Final Year Project | Secure UPI Transactions | ML-Powered Detection</p>"
    "</div>",
    unsafe_allow_html=True
)

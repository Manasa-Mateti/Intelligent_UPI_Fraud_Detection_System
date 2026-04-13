import json
import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report

# Load dataset (YOUR FILE)
df = pd.read_csv("creditcard.csv")

# ✅ FIXED: Use 'step' instead of 'Time'
df["hour"] = (df["step"] % 24).astype(int)

# ✅ FIXED: Use 'amount'
df["amount_log"] = np.log1p(df["amount"])

# Night transactions
df["night_txn"] = ((df["hour"] < 6) | (df["hour"] >= 22)).astype(int)

# Random state
np_random = np.random.RandomState(42)

# Transaction frequency (semi-realistic)
base_freq = (df["amount_log"] / df["amount_log"].max()) * 6

df["transaction_freq"] = (
    1
    + base_freq
    + df["night_txn"] * 2
    + np_random.randn(len(df)) * 0.5
).round().astype(int).clip(1, 12)

# Device change logic
df["device_change"] = (
    (df["hour"] < 5) | (df["amount_log"] > df["amount_log"].quantile(0.75))
).astype(int)

# Location change logic
df["location_change"] = (
    df["hour"].isin([0, 1, 2, 3, 4, 23])
    & (df["amount_log"] > df["amount_log"].quantile(0.70))
).astype(int)

# ✅ Feature columns
feature_columns = [
    "amount_log",
    "hour",
    "transaction_freq",
    "device_change",
    "location_change",
    "night_txn",
]

X = df[feature_columns]

# ✅ FIXED: Use 'isFraud'
y = df["isFraud"]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# Logistic Regression
lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
lr.fit(X_train, y_train)

# XGBoost
xgb = XGBClassifier(
    scale_pos_weight=(len(y_train) - sum(y_train)) / sum(y_train),
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)
xgb.fit(X_train, y_train)

# Evaluation
def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    print(f"\n" + "="*60)
    print(f"🤖 {name} - Evaluation Metrics")
    print("="*60)
    print(f"✅ Accuracy:   {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"🎯 Precision:  {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"📊 Recall:     {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"⭐ F1 Score:   {metrics['f1_score']:.4f}")
    print(f"📈 ROC AUC:    {metrics['roc_auc']:.4f}")
    print("="*60)
    print(classification_report(y_test, y_pred, zero_division=0))
    return metrics

lr_metrics = evaluate("Logistic Regression", lr, X_test, y_test)
xgb_metrics = evaluate("XGBoost", xgb, X_test, y_test)

# Save models
pickle.dump(lr, open("model_lr.pkl", "wb"))
pickle.dump(xgb, open("model_xgb.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

# Save evaluation metrics for dashboard display
model_metrics = {
    "Logistic Regression": lr_metrics,
    "XGBoost": xgb_metrics,
}
with open("model_metrics.json", "w") as metrics_file:
    json.dump(model_metrics, metrics_file, indent=2)

print("\n" + "="*60)
print("✅ Model Training Complete!")
print("="*60)
print("📁 Saved Files:")
print("   ✓ model_lr.pkl")
print("   ✓ model_xgb.pkl")
print("   ✓ scaler.pkl")
print("   ✓ model_metrics.json")
print(f"\n📊 Dataset Fraud Ratio: {y.mean():.4f} ({y.mean()*100:.2f}%)")
print(f"📈 Total Samples: {len(df)}")
print(f"🚨 Fraud Cases: {int(y.sum())}")
print(f"✅ Safe Cases: {len(df) - int(y.sum())}")
print("="*60)
print("🚀 Ready to deploy app.py")
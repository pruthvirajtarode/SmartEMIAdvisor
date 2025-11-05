# src/train_models.py
# Retrains classification and regression models on local dataset,
# encodes categorical columns, imputes missing values, prints metrics, and saves models.

import os
import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_absolute_error

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE, "data", "emi_prediction_dataset.csv")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset with shape: {df.shape}")

# Encode categorical columns
cat_cols = [c for c in df.columns if df[c].dtype == "object"]
encoders = {}
for c in cat_cols:
    le = LabelEncoder()
    df[c] = le.fit_transform(df[c].astype(str))
    encoders[c] = le
    print(f"Encoded: {c}")

# Impute missing values
imputer = SimpleImputer(strategy="median")
df[df.columns] = imputer.fit_transform(df[df.columns])
print("Imputed missing values with median.")

# If EMI_Eligible missing, create a synthetic target (simple rule)
if "EMI_Eligible" not in df.columns:
    df["EMI_Eligible"] = (df.get("credit_score", 0) > 700).astype(int)
    print("Created EMI_Eligible target based on credit_score > 700.")

# Features and target
X = df.drop(columns=["EMI_Eligible"])
y = df["EMI_Eligible"]

# Save column names for alignment later
pd.Series(X.columns).to_csv(os.path.join(MODEL_DIR, "feature_names.csv"), index=False)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Classifier trained. Test accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred))

# Save classifier
joblib.dump(clf, os.path.join(MODEL_DIR, "best_class_model.joblib"))

# Train regression model: estimate "max_monthly_emi" if available; otherwise derive
if "max_monthly_emi" in df.columns:
    yr = df["max_monthly_emi"]
else:
    # simple heuristic target: 40% of salary - other expenses
    yr = (df["monthly_salary"] * 0.4) - df["other_monthly_expenses"]
    yr = yr.clip(lower=0)

reg = LinearRegression()
reg.fit(X_train, yr.loc[X_train.index])
y_reg_pred = reg.predict(X_test)
print(f"Regression trained. R2: {r2_score(yr.loc[X_test.index], y_reg_pred):.4f}, MAE: {mean_absolute_error(yr.loc[X_test.index], y_reg_pred):.2f}")

# Save regression
joblib.dump(reg, os.path.join(MODEL_DIR, "best_reg_model.joblib"))

print("Models saved to 'models' folder.")

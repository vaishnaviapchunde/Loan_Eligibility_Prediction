"""
Loan Eligibility Prediction - Model Training Script
=====================================================
This script trains a Logistic Regression model on the loan prediction dataset.
It handles missing values, encodes categorical variables, and saves the model.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import pickle
import warnings
warnings.filterwarnings('ignore')

# ─── 1. LOAD DATASET ───────────────────────────────────────────────────────────
print("=" * 55)
print("  LOAN ELIGIBILITY PREDICTION - MODEL TRAINING")
print("=" * 55)

# Load the CSV file (must be in the same folder as this script)
try:
    df = pd.read_csv('train_u6lujuX_CVtuZ9i.csv')
    print(f"\n✅ Dataset loaded successfully! Shape: {df.shape}")
except FileNotFoundError:
    print("\n❌ ERROR: 'train_u6lujuX_CVtuZ9i.csv' not found!")
    print("   Please download it from Kaggle and place it in the loan_project/ folder.")
    exit(1)

print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# ─── 2. DATA PREPROCESSING ─────────────────────────────────────────────────────
print("\n🔧 Preprocessing data...")

# Drop the Loan_ID column (not useful for prediction)
df.drop('Loan_ID', axis=1, inplace=True)

# --- Handle Missing Values ---
# For categorical columns: fill with mode (most frequent value)
categorical_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# For numerical columns: fill with median
df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)

print(f"   Missing values after cleanup: {df.isnull().sum().sum()}")

# --- Encode Categorical Variables ---
# Convert text categories to numbers so the model can understand them
le = LabelEncoder()

encode_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
for col in encode_cols:
    df[col] = le.fit_transform(df[col])

print("   Categorical variables encoded ✅")
print(f"\nProcessed dataset sample:\n{df.head()}")

# ─── 3. SPLIT FEATURES AND TARGET ──────────────────────────────────────────────
# X = input features, y = target (Loan_Status: 0=Rejected, 1=Approved)
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

print(f"\n📊 Feature columns: {list(X.columns)}")
print(f"   Target distribution:\n{y.value_counts()}")

# ─── 4. TRAIN / TEST SPLIT ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n🔀 Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ─── 5. TRAIN THE MODEL ────────────────────────────────────────────────────────
print("\n🚀 Training Logistic Regression model...")

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

print("   Model training complete ✅")

# ─── 6. EVALUATE THE MODEL ─────────────────────────────────────────────────────
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n" + "=" * 55)
print("  MODEL EVALUATION RESULTS")
print("=" * 55)
print(f"\n📈 Accuracy: {accuracy * 100:.2f}%")
print(f"\n📊 Confusion Matrix:")
print(f"   [[TN={cm[0][0]}  FP={cm[0][1]}]")
print(f"    [FN={cm[1][0]}  TP={cm[1][1]}]]")
print(f"\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Rejected', 'Approved']))

# ─── 7. SAVE THE MODEL ─────────────────────────────────────────────────────────
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("=" * 55)
print("✅ Model saved as 'model.pkl' successfully!")
print("=" * 55)
print("\nNow run: python app.py  →  then open http://127.0.0.1:5000\n")

# 🏦 Loan Eligibility Prediction System

A complete ML-powered web app using **Logistic Regression**, **Flask**, and a sleek dark-themed UI.

---

## 📁 Project Structure

```
loan_project/
├── app.py                          ← Flask backend
├── train_model.py                  ← ML training script
├── model.pkl                       ← Saved model (created after training)
├── train_u6lujuX_CVtuZ9i.csv      ← Dataset (you must download this)
├── README.md
└── templates/
    └── index.html                  ← Frontend UI
```

---

## ⚙️ Step-by-Step Setup Guide

### Step 1 — Install Python (if not already)
Download from https://www.python.org/downloads/ (Python 3.8+ recommended)

---

### Step 2 — Install required libraries

Open your terminal / command prompt and run:

```bash
pip install flask pandas numpy scikit-learn
```

---

### Step 3 — Download the Dataset

1. Go to: https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset
2. Download the file: **train_u6lujuX_CVtuZ9i.csv**
3. Place it inside the `loan_project/` folder

---

### Step 4 — Train the Machine Learning Model

Navigate to the project folder and run:

```bash
cd loan_project
python train_model.py
```

✅ This will:
- Load and preprocess the dataset
- Train a Logistic Regression model
- Print accuracy + confusion matrix
- Save the model as `model.pkl`

**Expected output:**
```
✅ Dataset loaded successfully! Shape: (614, 13)
🔧 Preprocessing data...
🚀 Training Logistic Regression model...
📈 Accuracy: ~80%
✅ Model saved as 'model.pkl' successfully!
```

---

### Step 5 — Start the Flask Web App

```bash
python app.py
```

---

### Step 6 — Open in Browser

Visit: **http://127.0.0.1:5000**

Fill in the form and click **"Check Eligibility"** to get your prediction!

---

## 🧠 How It Works

| Step | What Happens |
|------|-------------|
| User fills form | HTML form collects 11 inputs |
| JS sends request | fetch() posts JSON to `/predict` |
| Flask receives it | Converts text → numbers |
| Model predicts | Logistic Regression returns 0 or 1 |
| Result shown | "Approved" ✅ or "Rejected" ❌ with confidence % |

---

## 📊 Features Used for Prediction

| Feature | Type | Values |
|---------|------|--------|
| Gender | Categorical | Male / Female |
| Married | Categorical | Yes / No |
| Dependents | Categorical | 0 / 1 / 2 / 3+ |
| Education | Categorical | Graduate / Not Graduate |
| Self_Employed | Categorical | Yes / No |
| ApplicantIncome | Numerical | Amount in ₹ |
| CoapplicantIncome | Numerical | Amount in ₹ |
| LoanAmount | Numerical | In thousands |
| Loan_Amount_Term | Numerical | In months |
| Credit_History | Binary | 1 (Good) / 0 (Bad) |
| Property_Area | Categorical | Urban / Semiurban / Rural |

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| `model.pkl not found` | Run `python train_model.py` first |
| `CSV not found` | Download dataset from Kaggle and put it in the folder |
| Port already in use | Change port in `app.py`: `app.run(port=5001)` |
| Module not found | Run `pip install flask pandas numpy scikit-learn` |

---

## 📝 Notes

- Model achieves ~78–82% accuracy on test data
- Credit History is the strongest predictor
- Built for **educational purposes** — not for real financial decisions

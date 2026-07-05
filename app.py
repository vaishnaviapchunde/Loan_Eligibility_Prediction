"""
Loan Eligibility Prediction - Flask Web Application
=====================================================
This Flask app serves the HTML frontend and handles predictions
using the trained Logistic Regression model (model.pkl).
"""

from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

# ─── Initialize Flask App ──────────────────────────────────────────────────────
app = Flask(__name__)

# ─── Load the Trained Model ────────────────────────────────────────────────────
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✅ Model loaded successfully!")
except FileNotFoundError:
    print("❌ ERROR: model.pkl not found! Run train_model.py first.")
    model = None


# ─── Route: Home Page ──────────────────────────────────────────────────────────
@app.route('/')
def home():
    """Render the main loan prediction form."""
    return render_template('index.html')


# ─── Route: Predict ────────────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts form data via POST, converts it to numeric format,
    runs the ML model, and returns the prediction result.
    """
    if model is None:
        return jsonify({'error': 'Model not loaded. Run train_model.py first.'})

    try:
        # --- Read form inputs ---
        data = request.get_json()

        # ── Encode categorical inputs to numbers ──────────────────────────────
        # Gender: Male=1, Female=0
        gender = 1 if data['gender'] == 'Male' else 0

        # Married: Yes=1, No=0
        married = 1 if data['married'] == 'Yes' else 0

        # Dependents: '3+' → 3, else integer
        dependents_raw = data['dependents']
        dependents = 3 if dependents_raw == '3+' else int(dependents_raw)

        # Education: Graduate=0, Not Graduate=1
        education = 0 if data['education'] == 'Graduate' else 1

        # Self Employed: Yes=1, No=0
        self_employed = 1 if data['self_employed'] == 'Yes' else 0

        # Income fields (numeric, direct)
        applicant_income   = float(data['applicant_income'])
        coapplicant_income = float(data['coapplicant_income'])
        loan_amount        = float(data['loan_amount'])
        loan_term          = float(data['loan_term'])

        # Credit History: 1=Good, 0=Bad
        credit_history = float(data['credit_history'])

        # Property Area: Rural=2, Semiurban=1, Urban=0
        # (matches LabelEncoder alphabetical order from training)
        area_map = {'Rural': 2, 'Semiurban': 1, 'Urban': 0}
        property_area = area_map[data['property_area']]

        # ── Build feature array (same column order as training data) ──────────
        features = np.array([[
            gender,
            married,
            dependents,
            education,
            self_employed,
            applicant_income,
            coapplicant_income,
            loan_amount,
            loan_term,
            credit_history,
            property_area
        ]])

        # ── Make prediction ───────────────────────────────────────────────────
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]

        # prediction: 1 = Approved, 0 = Rejected
        result = 'Approved' if prediction == 1 else 'Rejected'
        confidence = round(float(max(probability)) * 100, 1)

        return jsonify({
            'result': result,
            'confidence': confidence
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ─── Run the App ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n🌐 Starting Flask server...")
    print("   Open your browser at: http://127.0.0.1:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=True)

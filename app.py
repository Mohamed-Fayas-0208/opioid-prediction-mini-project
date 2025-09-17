from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import ollama
from scipy.sparse import csr_matrix, hstack
import re

# -----------------------------
# Load trained RF bundle
# -----------------------------
def clean_text_for_prediction(text):
    forbidden_terms = ["Dependent drug abuse (disorder)", "Overdose (disorder)"]
    if pd.isna(text):
        return ""
    items = [item.strip() for item in text.split(",")]
    items = [i for i in items if i not in forbidden_terms]
    items = [re.sub(r"\(.*?\)", "", i).strip() for i in items]
    return " ".join(items)

bundle = joblib.load(r"D:\synthea\rf_bundle_undersampled.joblib")

rf = bundle["model"]
sfm = bundle["sfm"]
scaler = bundle["scaler"]
ohe = bundle["ohe"]
tfidf_diag = bundle["tfidf_diag"]
tfidf_proc = bundle["tfidf_proc"]
cleaner = bundle["cleaner"]

# -----------------------------
# Flask App
# -----------------------------
app = Flask(__name__)
CORS(app)

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Opioid Risk Prediction API is running"}), 200

# -----------------------------
# Feature preparation function
# -----------------------------
def prepare_features(df, bundle):
    # Clean text fields
    df["diagnosis_clean"] = df["diagnosis"].apply(cleaner)
    df["procedures_clean"] = df["procedures"].apply(cleaner)

    # TF-IDF
    X_diag = tfidf_diag.transform(df["diagnosis_clean"])
    X_proc = tfidf_proc.transform(df["procedures_clean"])

    # Category counts
    def count_categories(text):
        categories = ["(disorder)", "(finding)", "(procedure)", "(situation)", "(regime/therapy)"]
        counts = {cat.strip("()"): text.count(cat) for cat in categories}
        return pd.Series(counts)

    diag_counts = df["diagnosis"].fillna("").apply(count_categories)
    proc_counts = df["procedures"].fillna("").apply(count_categories)
    category_features = diag_counts.add(proc_counts, fill_value=0)

    # Structured features
    structured = df.drop(columns=["diagnosis", "procedures", "diagnosis_clean", "procedures_clean"], errors="ignore")
    cat_cols = structured.select_dtypes(include=["object"]).columns
    num_cols = structured.select_dtypes(include=["int64", "float64"]).columns

    structured_cat = ohe.transform(structured[cat_cols])
    structured_num = scaler.transform(structured[num_cols])

    structured_final = hstack([csr_matrix(structured_num), structured_cat])

    # Combine all features
    X_full = hstack([structured_final, X_diag, X_proc, category_features.values])

    # Apply feature selection
    X_sel = sfm.transform(X_full.toarray())

    return X_sel

# -----------------------------
# Prediction Endpoint
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Convert input into DataFrame
        df_input = pd.DataFrame([data])  
        df_input = df_input.drop(columns=["Total_Opiod", "income", "id", "name"])

        # Prepare features
        X_new = prepare_features(df_input, bundle)

        # Predict
        pred = rf.predict(X_new)[0]
        prob = rf.predict_proba(X_new)[0][1]

        risk_message = (
            f"🔴 High Risk of Opioid Addiction (Confidence: {prob*100:.2f}%)"
            if pred == 1
            else f"🟢 Low Risk of Opioid Addiction (Confidence: {(1-prob)*100:.2f}%)"
        )

        # -----------------------------
        # Ollama recommendation
        # -----------------------------
        ollama_response = ollama.chat(
            model="mistral",
            messages=[
                {"role": "user", "content": f"Patient data: {data}. Predicted risk: {risk_message}. Provide medical advice to reduce opioid dependency risk."}
            ]
        )

        return jsonify({
            "risk_prediction": risk_message,
            "ai_analysis": ollama_response["message"]["content"]
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)


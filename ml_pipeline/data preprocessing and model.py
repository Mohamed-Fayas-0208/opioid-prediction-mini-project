# Random Forest with undersampling + class weighting
import numpy as np
import pandas as pd
import joblib
import time
import re

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.feature_selection import SelectFromModel
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix, hstack
from sklearn.utils import resample

# ------------------------
# 1. Load dataset
# ------------------------
df = pd.read_csv(r"D:\synthea\dataset\final_dataset.csv")
df = df.drop(columns=["Total_Opiod", "income", "id", "name"])

# Forbidden terms (label leakage)
forbidden_terms = ["Dependent drug abuse (disorder)", "Overdose (disorder)"]

def clean_text_for_prediction(text):
    """Remove forbidden terms and strip bracket labels like (disorder)."""
    if pd.isna(text):
        return ""
    items = [item.strip() for item in text.split(",")]
    items = [i for i in items if i not in forbidden_terms]
    items = [re.sub(r"\(.*?\)", "", i).strip() for i in items]
    return " ".join(items)

df["diagnosis_clean"] = df["diagnosis"].apply(clean_text_for_prediction)
df["procedures_clean"] = df["procedures"].apply(clean_text_for_prediction)

# ------------------------
# 2. Text features (TF-IDF)
# ------------------------
tfidf_diag = TfidfVectorizer(max_features=500, stop_words="english")
tfidf_proc = TfidfVectorizer(max_features=500, stop_words="english")

X_diag = tfidf_diag.fit_transform(df["diagnosis_clean"])
X_proc = tfidf_proc.fit_transform(df["procedures_clean"])

# ------------------------
# 3. Category counts
# ------------------------
def count_categories(text):
    categories = ["(disorder)", "(finding)", "(procedure)", "(situation)", "(regime/therapy)"]
    counts = {cat.strip("()"): text.count(cat) for cat in categories}
    return pd.Series(counts)

diag_counts = df["diagnosis"].fillna("").apply(count_categories)
proc_counts = df["procedures"].fillna("").apply(count_categories)
category_features = diag_counts.add(proc_counts, fill_value=0)

# ------------------------
# 4. Structured features
# ------------------------
structured = df.drop(columns=["diagnosis", "procedures", "diagnosis_clean", "procedures_clean", "oud_relief"])
cat_cols = structured.select_dtypes(include=["object"]).columns
num_cols = structured.select_dtypes(include=["int64", "float64"]).columns

ohe = OneHotEncoder(handle_unknown="ignore")
structured_cat = ohe.fit_transform(structured[cat_cols])

scaler = StandardScaler()
structured_num = scaler.fit_transform(structured[num_cols])

structured_final = hstack([csr_matrix(structured_num), structured_cat])

# ------------------------
# 5. Combine all features
# ------------------------
X_full = hstack([structured_final, X_diag, X_proc, category_features.values])
y = df["oud_relief"].astype(int)

# ------------------------
# 6. Train/test split
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.2, random_state=42, stratify=y)

# ------------------------
# 7. Undersample negatives in training set
# ------------------------
train_df = pd.DataFrame({"y": y_train})
train_df["idx"] = range(len(y_train))

pos_idx = train_df[train_df["y"] == 1]["idx"].values
neg_idx = train_df[train_df["y"] == 0]["idx"].values

neg_idx_down = resample(
    neg_idx,
    replace=False,
    n_samples=len(pos_idx) * 3,  # keep 3x negatives vs positives
    random_state=42
)

final_idx = np.concatenate([pos_idx, neg_idx_down])
X_train = X_train[final_idx]
y_train = y_train.iloc[final_idx]

print(f"Training set after undersampling: {sum(y_train==0)} negatives, {sum(y_train==1)} positives")

# ------------------------
# 8. Feature selection
# ------------------------
sel_model = ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=42)
sel_model.fit(X_train.toarray(), y_train)

sfm = SelectFromModel(sel_model, threshold="median", prefit=True)
X_train_sel = sfm.transform(X_train.toarray())
X_test_sel  = sfm.transform(X_test.toarray())

print("Selected feature count:", X_train_sel.shape[1])

# ------------------------
# 9. Train final RF
# ------------------------
rf = RandomForestClassifier(
    n_estimators=300,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced"  # still account for imbalance
)

t0 = time.time()
rf.fit(X_train_sel, y_train)
print("RF trained in {:.1f}s".format(time.time()-t0))


# Test performance
y_test_pred = rf.predict(X_test_sel)
y_test_proba = rf.predict_proba(X_test_sel)[:, 1]
print("\n--- Test Performance ---")
print("ROC AUC (test):", roc_auc_score(y_test, y_test_proba))
print(classification_report(y_test, y_test_pred))


# ------------------------
# 11. Save everything
# ------------------------
structured_feature_names = list(num_cols) + list(ohe.get_feature_names_out(cat_cols))
diag_feature_names = [f"diag_{t}" for t in tfidf_diag.get_feature_names_out()]
proc_feature_names = [f"proc_{t}" for t in tfidf_proc.get_feature_names_out()]
cat_count_names = list(category_features.columns)

all_feature_names = structured_feature_names + diag_feature_names + proc_feature_names + cat_count_names
selected_features = [f for f, keep in zip(all_feature_names, sfm.get_support()) if keep]

bundle = {
    "model": rf,
    "sfm": sfm,
    "scaler": scaler,
    "ohe": ohe,
    "tfidf_diag": tfidf_diag,
    "tfidf_proc": tfidf_proc,
    "all_features": all_feature_names,
    "selected_features": selected_features,
    "cleaner": clean_text_for_prediction
}

# joblib.dump(bundle, r"D:\synthea\rf_bundle_undersampled.joblib")
print("✅ Model + preprocessing + selected features saved")

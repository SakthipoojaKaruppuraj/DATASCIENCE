
import time
from pathlib import Path

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNClassifier

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" if (BASE_DIR.parent / "data").exists() else BASE_DIR / "data"

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

print("Original training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# --------------------------------------------------
# 2. STRATIFIED TRAINING SUBSET
# --------------------------------------------------

X_train_subset, _, y_train_subset, _ = train_test_split(
    X_train,
    y_train,
    train_size=1000,
    stratify=y_train,
    random_state=42
)

print("TabPFN training subset:", X_train_subset.shape)


# --------------------------------------------------
# 3. IDENTIFY CATEGORICAL FEATURES
# --------------------------------------------------

categorical_columns = X_train_subset.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

categorical_indices = [
    X_train_subset.columns.get_loc(column)
    for column in categorical_columns
]

print("Categorical columns:", categorical_columns)
print("Categorical indices:", categorical_indices)


# --------------------------------------------------
# 4. INITIALIZE TABPFN
# --------------------------------------------------

model = TabPFNClassifier(
    n_estimators=4,
    categorical_features_indices=categorical_indices,
    device="cpu"
)


# --------------------------------------------------
# 5. MODEL CONTEXT / FIT
# --------------------------------------------------

start_time = time.time()

model.fit(X_train_subset, y_train_subset)

training_time = time.time() - start_time

print("TabPFN context preparation completed.")


# --------------------------------------------------
# 6. PREDICTION
# --------------------------------------------------

start_time = time.time()

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

inference_time = time.time() - start_time


# --------------------------------------------------
# 7. EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)
pr_auc = average_precision_score(y_test, y_prob)

cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("TABPFN MODEL RESULTS")
print("=" * 60)

print(f"Accuracy       : {accuracy:.4f}")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"F1 Score       : {f1:.4f}")
print(f"ROC-AUC        : {roc_auc:.4f}")
print(f"PR-AUC         : {pr_auc:.4f}")

print(f"\nTrue Negatives : {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives : {tp}")

print(f"\nContext Setup Time : {training_time:.2f} seconds")
print(f"Inference Time     : {inference_time:.2f} seconds")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(cm)


# --------------------------------------------------
# 9. SAVE METRICS
# --------------------------------------------------

results = pd.DataFrame([{
    "Model": "TabPFN",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC-AUC": roc_auc,
    "PR-AUC": pr_auc,
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp,
    "Training_Time": training_time,
    "Inference_Time": inference_time,
    "Training_Samples": len(X_train_subset)
}])

results.to_csv(DATA_DIR / "tabpfn_metrics.csv", index=False)

print(f"\nMetrics saved to {DATA_DIR / 'tabpfn_metrics.csv'}")

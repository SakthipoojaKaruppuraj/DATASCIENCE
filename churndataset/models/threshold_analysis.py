
# models/threshold_analysis.py

import os
import json
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import StratifiedKFold, cross_val_predict

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


# ============================================================
# 1. PATHS
# ============================================================

DATA_DIR = "data"

X_train_path = os.path.join(DATA_DIR, "X_train.csv")
y_train_path = os.path.join(DATA_DIR, "y_train.csv")
params_path = os.path.join(DATA_DIR, "best_hyperparameters.json")

lr_output_path = os.path.join(DATA_DIR, "lr_threshold_results.csv")
gb_output_path = os.path.join(DATA_DIR, "gb_threshold_results.csv")
summary_path = os.path.join(DATA_DIR, "threshold_best_results.csv")


# ============================================================
# 2. LOAD DATA
# ============================================================

X_train = pd.read_csv(X_train_path)
y_train = pd.read_csv(y_train_path).squeeze("columns")

with open(params_path, "r") as file:
    best_params = json.load(file)

print("=" * 60)
print("CLASSIFICATION THRESHOLD ANALYSIS")
print("=" * 60)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


# ============================================================
# 3. IDENTIFY FEATURE TYPES
# ============================================================

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()


# ============================================================
# 4. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="drop"
)


# ============================================================
# 5. CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# 6. RECONSTRUCT TUNED MODELS
# ============================================================

lr_params = best_params["Logistic Regression Balanced"]
gb_params = best_params["Gradient Boosting"]


lr_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            )
        )
    ]
)

lr_pipeline.set_params(**lr_params)


gb_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            GradientBoostingClassifier(
                random_state=42
            )
        )
    ]
)

gb_pipeline.set_params(**gb_params)


# ============================================================
# 7. GENERATE OUT-OF-FOLD PROBABILITIES
# ============================================================

print("\nGenerating Logistic Regression OOF probabilities...")

lr_oof_probabilities = cross_val_predict(
    lr_pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]


print("\nGenerating Gradient Boosting OOF probabilities...")

gb_oof_probabilities = cross_val_predict(
    gb_pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]


# ============================================================
# 8. THRESHOLD EVALUATION FUNCTION
# ============================================================

def evaluate_thresholds(y_true, probabilities, model_name):

    thresholds = np.arange(0.10, 0.91, 0.02)

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "Model": model_name,
            "Threshold": round(float(threshold), 2),
            "Accuracy": accuracy_score(
                y_true, predictions
            ),
            "Precision": precision_score(
                y_true, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_true, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_true, predictions, zero_division=0
            ),
            "ROC_AUC": roc_auc_score(
                y_true, probabilities
            ),
            "PR_AUC": average_precision_score(
                y_true, probabilities
            )
        })

    return pd.DataFrame(results)


# ============================================================
# 9. EVALUATE BOTH MODELS
# ============================================================

lr_results = evaluate_thresholds(
    y_train,
    lr_oof_probabilities,
    "Logistic Regression Balanced Tuned"
)

gb_results = evaluate_thresholds(
    y_train,
    gb_oof_probabilities,
    "Gradient Boosting Tuned"
)


# ============================================================
# 10. SAVE THRESHOLD RESULTS
# ============================================================

lr_results.to_csv(
    lr_output_path,
    index=False
)

gb_results.to_csv(
    gb_output_path,
    index=False
)


# ============================================================
# 11. SELECT BEST F1 THRESHOLD
# ============================================================

lr_best = lr_results.loc[
    lr_results["F1"].idxmax()
]

gb_best = gb_results.loc[
    gb_results["F1"].idxmax()
]


best_results = pd.DataFrame([
    lr_best,
    gb_best
])

best_results.to_csv(
    summary_path,
    index=False
)


# ============================================================
# 12. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("BEST THRESHOLD RESULTS")
print("=" * 60)

print(
    best_results[
        [
            "Model",
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC_AUC",
            "PR_AUC"
        ]
    ].to_string(index=False)
)


# ============================================================
# 13. DISPLAY DEFAULT THRESHOLD RESULTS
# ============================================================

print("\n" + "=" * 60)
print("RESULTS AT THRESHOLD 0.50")
print("=" * 60)

lr_default = lr_results.iloc[
    (lr_results["Threshold"] - 0.50).abs().argmin()
]

gb_default = gb_results.iloc[
    (gb_results["Threshold"] - 0.50).abs().argmin()
]

print("\nLogistic Regression Balanced:")
print(lr_default.to_string())

print("\nGradient Boosting:")
print(gb_default.to_string())


# ============================================================
# 14. DISPLAY SAVED FILES
# ============================================================

print("\nSaved files:")
print(lr_output_path)
print(gb_output_path)
print(summary_path)

print("\nThreshold analysis completed successfully!")

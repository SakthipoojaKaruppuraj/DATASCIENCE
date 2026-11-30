
# models/final_test_evaluation.py

import os
import json
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# ============================================================
# 1. PATHS
# ============================================================

DATA_DIR = "data"

X_train_path = os.path.join(DATA_DIR, "X_train.csv")
X_test_path = os.path.join(DATA_DIR, "X_test.csv")
y_train_path = os.path.join(DATA_DIR, "y_train.csv")
y_test_path = os.path.join(DATA_DIR, "y_test.csv")

params_path = os.path.join(DATA_DIR, "best_hyperparameters.json")

output_path = os.path.join(
    DATA_DIR,
    "final_test_evaluation.csv"
)

predictions_path = os.path.join(
    DATA_DIR,
    "final_test_predictions.csv"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

X_train = pd.read_csv(X_train_path)
X_test = pd.read_csv(X_test_path)

y_train = pd.read_csv(y_train_path).squeeze("columns")
y_test = pd.read_csv(y_test_path).squeeze("columns")

with open(params_path, "r") as file:
    best_params = json.load(file)


print("=" * 60)
print("FINAL TEST EVALUATION")
print("=" * 60)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)


# ============================================================
# 3. IDENTIFY FEATURE TYPES
# ============================================================

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCategorical features:", len(categorical_features))
print("Numeric features:", len(numeric_features))


# ============================================================
# 4. PREPROCESSING FUNCTION
# ============================================================

def create_preprocessor():

    return ColumnTransformer(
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
# 5. RECONSTRUCT TUNED MODELS
# ============================================================

# Logistic Regression

lr_pipeline = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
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

lr_pipeline.set_params(
    **best_params["Logistic Regression Balanced"]
)


# Gradient Boosting

gb_pipeline = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        (
            "model",
            GradientBoostingClassifier(
                random_state=42
            )
        )
    ]
)

gb_pipeline.set_params(
    **best_params["Gradient Boosting"]
)


# ============================================================
# 6. TRAIN MODELS ON FULL TRAINING DATA
# ============================================================

print("\nTraining tuned Logistic Regression...")

lr_pipeline.fit(
    X_train,
    y_train
)

print("Logistic Regression training completed.")


print("\nTraining tuned Gradient Boosting...")

gb_pipeline.fit(
    X_train,
    y_train
)

print("Gradient Boosting training completed.")


# ============================================================
# 7. GENERATE TEST PROBABILITIES
# ============================================================

print("\nGenerating test probabilities...")

lr_probabilities = lr_pipeline.predict_proba(
    X_test
)[:, 1]

gb_probabilities = gb_pipeline.predict_proba(
    X_test
)[:, 1]


# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model_name,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Model": model_name,
        "Threshold": threshold,

        "Accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_test,
            probabilities
        ),

        "PR_AUC": average_precision_score(
            y_test,
            probabilities
        ),

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# ============================================================
# 9. EVALUATE MODELS
# ============================================================

results = []

# Logistic Regression at selected threshold

results.append(
    evaluate_model(
        "Logistic Regression Balanced Tuned",
        lr_probabilities,
        0.56
    )
)


# Gradient Boosting at selected threshold

results.append(
    evaluate_model(
        "Gradient Boosting Tuned (Threshold 0.32)",
        gb_probabilities,
        0.32
    )
)


# Gradient Boosting at default threshold

results.append(
    evaluate_model(
        "Gradient Boosting Tuned (Threshold 0.50)",
        gb_probabilities,
        0.50
    )
)


# ============================================================
# 10. SAVE EVALUATION METRICS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    output_path,
    index=False
)


# ============================================================
# 11. DISPLAY FINAL TEST METRICS
# ============================================================

print("\n" + "=" * 60)
print("FINAL TEST METRICS")
print("=" * 60)

print(
    results_df[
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
# 12. DISPLAY CONFUSION MATRIX COUNTS
# ============================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX COUNTS")
print("=" * 60)

print(
    results_df[
        [
            "Model",
            "TN",
            "FP",
            "FN",
            "TP"
        ]
    ].to_string(index=False)
)


# ============================================================
# 13. SAVE INDIVIDUAL TEST PREDICTIONS
# ============================================================

test_predictions = pd.DataFrame({
    "Actual_Churn": y_test
})

test_predictions["LR_Probability"] = lr_probabilities

test_predictions["LR_Prediction"] = (
    lr_probabilities >= 0.56
).astype(int)


test_predictions["GB_Probability"] = gb_probabilities

test_predictions["GB_Prediction_032"] = (
    gb_probabilities >= 0.32
).astype(int)

test_predictions["GB_Prediction_050"] = (
    gb_probabilities >= 0.50
).astype(int)


test_predictions.to_csv(
    predictions_path,
    index=False
)


# ============================================================
# 14. DISPLAY SAVED FILES
# ============================================================

print("\nSaved files:")
print(output_path)
print(predictions_path)

print("\nFinal test evaluation completed successfully!")

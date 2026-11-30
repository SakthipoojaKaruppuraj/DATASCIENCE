# models/hyperparameter_tuning.py

import os
import json
import time
import numpy as np
import pandas as pd

from scipy.stats import loguniform

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from sklearn.metrics import (
    make_scorer,
    f1_score,
    precision_score,
    recall_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier


# ============================================================
# 1. PATHS
# ============================================================

DATA_DIR = "data"
MODEL_DIR = "models"

X_train_path = os.path.join(DATA_DIR, "X_train.csv")
y_train_path = os.path.join(DATA_DIR, "y_train.csv")

output_path = os.path.join(DATA_DIR, "hyperparameter_tuning_results.csv")
params_path = os.path.join(DATA_DIR, "best_hyperparameters.json")


# ============================================================
# 2. LOAD TRAINING DATA
# ============================================================

X_train = pd.read_csv(X_train_path)
y_train = pd.read_csv(y_train_path).squeeze("columns")

print("=" * 60)
print("HYPERPARAMETER TUNING")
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

print("\nCategorical features:", len(categorical_features))
print("Numeric features:", len(numeric_features))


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
# 6. SCORING METRICS
# ============================================================

scoring = {
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision"
}


# ============================================================
# 7. LOGISTIC REGRESSION BALANCED
# ============================================================

print("\n" + "=" * 60)
print("TUNING: LOGISTIC REGRESSION BALANCED")
print("=" * 60)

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

lr_param_distributions = {
    "model__C": loguniform(0.001, 100),
    "model__solver": ["lbfgs", "liblinear"]
}

lr_search = RandomizedSearchCV(
    estimator=lr_pipeline,
    param_distributions=lr_param_distributions,
    n_iter=20,
    scoring=scoring,
    refit="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

start_time = time.time()

lr_search.fit(X_train, y_train)

lr_tuning_time = time.time() - start_time

print("\nBest Logistic Regression Parameters:")
print(lr_search.best_params_)

print("\nBest Logistic Regression CV F1:")
print(round(lr_search.best_score_, 4))

print("\nLogistic Regression Tuning Time:")
print(round(lr_tuning_time, 2), "seconds")


# ============================================================
# 8. GRADIENT BOOSTING
# ============================================================

print("\n" + "=" * 60)
print("TUNING: GRADIENT BOOSTING")
print("=" * 60)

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

gb_param_distributions = {
    "model__n_estimators": [50, 100, 150, 200, 250, 300],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15],
    "model__max_depth": [1, 2, 3, 4, 5],
    "model__min_samples_split": [2, 5, 10, 15, 20],
    "model__min_samples_leaf": [1, 2, 4, 6, 8, 10],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__max_features": [None, "sqrt", "log2"]
}

gb_search = RandomizedSearchCV(
    estimator=gb_pipeline,
    param_distributions=gb_param_distributions,
    n_iter=30,
    scoring=scoring,
    refit="f1",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

start_time = time.time()

gb_search.fit(X_train, y_train)

gb_tuning_time = time.time() - start_time

print("\nBest Gradient Boosting Parameters:")
print(gb_search.best_params_)

print("\nBest Gradient Boosting CV F1:")
print(round(gb_search.best_score_, 4))

print("\nGradient Boosting Tuning Time:")
print(round(gb_tuning_time, 2), "seconds")


# ============================================================
# 9. EXTRACT BEST CV METRICS
# ============================================================

def extract_best_metrics(search, model_name, tuning_time):

    best_index = search.best_index_
    cv_results = search.cv_results_

    return {
        "Model": model_name,
        "Accuracy": cv_results["mean_test_accuracy"][best_index]
        if "mean_test_accuracy" in cv_results else np.nan,
        "Precision": cv_results["mean_test_precision"][best_index],
        "Recall": cv_results["mean_test_recall"][best_index],
        "F1": cv_results["mean_test_f1"][best_index],
        "ROC_AUC": cv_results["mean_test_roc_auc"][best_index],
        "PR_AUC": cv_results["mean_test_pr_auc"][best_index],
        "F1_Std": cv_results["std_test_f1"][best_index],
        "Tuning_Time_Seconds": tuning_time
    }


lr_summary = extract_best_metrics(
    lr_search,
    "Logistic Regression Balanced Tuned",
    lr_tuning_time
)

gb_summary = extract_best_metrics(
    gb_search,
    "Gradient Boosting Tuned",
    gb_tuning_time
)


# ============================================================
# 10. SAVE SUMMARY
# ============================================================

results_df = pd.DataFrame([
    lr_summary,
    gb_summary
])

results_df = results_df.sort_values(
    by="F1",
    ascending=False
)

results_df.to_csv(output_path, index=False)


# ============================================================
# 11. SAVE BEST PARAMETERS
# ============================================================

best_params = {
    "Logistic Regression Balanced": lr_search.best_params_,
    "Gradient Boosting": gb_search.best_params_
}

with open(params_path, "w") as file:
    json.dump(best_params, file, indent=4)


# ============================================================
# 12. SAVE COMPLETE SEARCH RESULTS
# ============================================================

lr_complete_results = pd.DataFrame(lr_search.cv_results_)
lr_complete_results.to_csv(
    os.path.join(DATA_DIR, "lr_tuning_search_results.csv"),
    index=False
)

gb_complete_results = pd.DataFrame(gb_search.cv_results_)
gb_complete_results.to_csv(
    os.path.join(DATA_DIR, "gb_tuning_search_results.csv"),
    index=False
)


# ============================================================
# 13. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING SUMMARY")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nBest Parameters:")
print(json.dumps(best_params, indent=4))

print("\nSaved files:")
print(output_path)
print(params_path)
print("data/lr_tuning_search_results.csv")
print("data/gb_tuning_search_results.csv")

print("\nHyperparameter tuning completed successfully!")
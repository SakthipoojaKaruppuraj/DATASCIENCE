
import os
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")

X_train_path = os.path.join(DATA_DIR, "X_train.csv")
y_train_path = os.path.join(DATA_DIR, "y_train.csv")

output_path = os.path.join(DATA_DIR, "cross_validation_results.csv")

# --------------------------------------------------
# 2. LOAD TRAINING DATA
# --------------------------------------------------

X_train = pd.read_csv(X_train_path)
y_train = pd.read_csv(y_train_path).squeeze()

print("=" * 60)
print("STRATIFIED 5-FOLD CROSS VALIDATION")
print("=" * 60)

print("Training data shape:", X_train.shape)
print("Target shape:", y_train.shape)

# --------------------------------------------------
# 3. IDENTIFY FEATURE TYPES
# --------------------------------------------------

categorical_features = X_train.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCategorical features:", len(categorical_features))
print("Numeric features:", len(numeric_features))

# --------------------------------------------------
# 4. PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000
    ),

    "Logistic Regression Balanced": LogisticRegression(
        class_weight="balanced",
        max_iter=2000
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}

# --------------------------------------------------
# 6. ADD XGBOOST
# --------------------------------------------------

try:
    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )

except ImportError:
    print("\nXGBoost is not installed.")
    print("XGBoost will be skipped.")

# --------------------------------------------------
# 7. CROSS VALIDATION CONFIGURATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision"
}

# --------------------------------------------------
# 8. RUN CROSS VALIDATION
# --------------------------------------------------

results = []

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    start_time = time.time()

    cv_results = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1
    )

    total_time = time.time() - start_time

    # ----------------------------------------------
    # 9. COLLECT RESULTS
    # ----------------------------------------------

    result = {
        "Model": model_name,

        "Accuracy_Mean": np.mean(cv_results["test_accuracy"]),
        "Accuracy_Std": np.std(cv_results["test_accuracy"]),

        "Precision_Mean": np.mean(cv_results["test_precision"]),
        "Precision_Std": np.std(cv_results["test_precision"]),

        "Recall_Mean": np.mean(cv_results["test_recall"]),
        "Recall_Std": np.std(cv_results["test_recall"]),

        "F1_Mean": np.mean(cv_results["test_f1"]),
        "F1_Std": np.std(cv_results["test_f1"]),

        "ROC_AUC_Mean": np.mean(cv_results["test_roc_auc"]),
        "ROC_AUC_Std": np.std(cv_results["test_roc_auc"]),

        "PR_AUC_Mean": np.mean(cv_results["test_pr_auc"]),
        "PR_AUC_Std": np.std(cv_results["test_pr_auc"]),

        "Train_F1_Mean": np.mean(cv_results["train_f1"]),
        "Train_F1_Std": np.std(cv_results["train_f1"]),

        "Fit_Time_Mean": np.mean(cv_results["fit_time"]),
        "Score_Time_Mean": np.mean(cv_results["score_time"]),

        "Total_CV_Time": total_time
    }

    results.append(result)

    print(f"Accuracy : {result['Accuracy_Mean']:.4f}")
    print(f"Precision: {result['Precision_Mean']:.4f}")
    print(f"Recall   : {result['Recall_Mean']:.4f}")
    print(f"F1 Score : {result['F1_Mean']:.4f}")
    print(f"ROC-AUC  : {result['ROC_AUC_Mean']:.4f}")
    print(f"PR-AUC   : {result['PR_AUC_Mean']:.4f}")

    print(f"Train F1 : {result['Train_F1_Mean']:.4f}")
    print(f"CV Time  : {total_time:.2f} seconds")

# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Mean",
    ascending=False
)

results_df.to_csv(output_path, index=False)

# --------------------------------------------------
# 11. DISPLAY SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("CROSS VALIDATION SUMMARY")
print("=" * 60)

display_columns = [
    "Model",
    "Accuracy_Mean",
    "Precision_Mean",
    "Recall_Mean",
    "F1_Mean",
    "F1_Std",
    "ROC_AUC_Mean",
    "PR_AUC_Mean"
]

print(
    results_df[display_columns].to_string(index=False)
)

print("\nResults saved to:", output_path)

print("\nCross-validation completed.")

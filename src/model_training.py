from pathlib import Path
import pandas as pd
import joblib
import numpy as np
from dataprocessing import prepare_data

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    GridSearchCV,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    make_scorer,
    recall_score,
    precision_score,
)


# =========================================================
# FEATURE GROUPS
# =========================================================

BASE_NUMERICAL_FEATURES = [
    "Age",
    "NRS_pain",
    "SBP",
    "DBP",
    "HR",
    "RR",
    "BT",
]

CATEGORICAL_FEATURES = [
    "Sex",
    "Injury",
    "Mental",
    "Pain",
]

TEXT_FEATURE = "Chief_complain"


# =========================================================
# PREPROCESSING
# =========================================================


def create_preprocessor(include_saturation=False):
    """Creates preprocessing transformations for numerical, categorical and text features."""

    numerical_features = BASE_NUMERICAL_FEATURES.copy()
    if include_saturation:
        numerical_features.append("Saturation")

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    text_transformer = TfidfVectorizer(
        lowercase=True,
        max_features=500,
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_features),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("text", text_transformer, TEXT_FEATURE),
        ]
    )


def build_models(include_saturation=False):
    """Builds the three candidate pipelines with identical preprocessing."""

    preprocessor = create_preprocessor(include_saturation=include_saturation)

    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Support Vector Machine": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


# =========================================================
# SCORING / CROSS-VALIDATION
# =========================================================


def create_scoring():
    return {
        "accuracy": "accuracy",
        "precision_emergency": "precision",
        "precision_non_emergency": make_scorer(
            precision_score,
            pos_label=0,
            zero_division=0,
        ),
        "recall_emergency": "recall",
        "recall_non_emergency": make_scorer(
            recall_score,
            pos_label=0,
            zero_division=0,
        ),
        "f1_emergency": "f1",
        "roc_auc": "roc_auc",
    }

def evaluate_missing_vitals(model, X_test, y_test):
    scenarios = {
        "Full data": [],
        "Blood pressure missing": ["SBP", "DBP"],
        "Heart rate missing": ["HR"],
        "Respiratory rate missing": ["RR"],
        "Body temperature missing": ["BT"],
    }

    for name, missing_columns in scenarios.items():
        X_modified = X_test.copy()

        for column in missing_columns:
            X_modified[column] = np.nan

        y_pred = model.predict(X_modified)

        print("\n", name)
        print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
        print(
            "Emergency Recall:",
            round(recall_score(y_test, y_pred, pos_label=1), 4)
        )
        print(
            "Emergency Precision:",
            round(precision_score(y_test, y_pred, pos_label=1), 4)
        )

def cross_validate_model(model_name, model, X_train, y_train, cv, scoring):
    """Evaluates a model only on the training subset using Stratified 10-Fold CV."""

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    print("\n" + "=" * 70)
    print(f"{model_name} - 10-Fold Cross-Validation (TRAINING DATA ONLY)")
    print("=" * 70)

    metric_names = [
        ("Accuracy", "test_accuracy"),
        ("Emergency Precision", "test_precision_emergency"),
        ("Non-Emergency Precision", "test_precision_non_emergency"),
        ("Emergency Recall", "test_recall_emergency"),
        ("Non-Emergency Recall", "test_recall_non_emergency"),
        ("Emergency F1", "test_f1_emergency"),
        ("ROC-AUC", "test_roc_auc"),
    ]

    for label, key in metric_names:
        print(
            f"{label}: ",
            round(results[key].mean(), 4),
            "+/-",
            round(results[key].std(), 4),
            sep="",
        )

    return results


def summarize_cv_results(results):
    """Returns mean CV metrics in a compact dictionary for table creation."""
    return {
        "accuracy": results["test_accuracy"].mean(),
        "precision_non_emergency": results["test_precision_non_emergency"].mean(),
        "precision_emergency": results["test_precision_emergency"].mean(),
        "recall_non_emergency": results["test_recall_non_emergency"].mean(),
        "recall_emergency": results["test_recall_emergency"].mean(),
        "f1_emergency": results["test_f1_emergency"].mean(),
        "roc_auc": results["test_roc_auc"].mean(),
    }


def saturation_experiment(X_train_with_sat, y_train, cv, scoring):
    """
    Compares every candidate model with and without Saturation using only
    the training subset. The independent test set is not used here.
    """

    print("\n" + "#" * 70)
    print("SATURATION EXPERIMENT - TRAINING DATA ONLY")
    print("#" * 70)

    X_train_without_sat = X_train_with_sat.drop(columns=["Saturation"])
    experiment_rows = []

    for include_saturation in [False, True]:
        X_current = (
            X_train_with_sat
            if include_saturation
            else X_train_without_sat
        )
        models = build_models(include_saturation=include_saturation)

        for model_name, model in models.items():
            results = cross_validate(
                model,
                X_current,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
            )
            summary = summarize_cv_results(results)
            summary.update(
                {
                    "model": model_name,
                    "saturation": "Included" if include_saturation else "Excluded",
                }
            )
            experiment_rows.append(summary)

    print("\nTable 3.3 replacement - CV means")
    print(
        "Model | Saturation | Accuracy | Non-Emergency Precision | "
        "Emergency Precision | Non-Emergency Recall | Emergency Recall"
    )
    for row in experiment_rows:
        print(
            f"{row['model']} | {row['saturation']} | "
            f"{row['accuracy']:.4f} | "
            f"{row['precision_non_emergency']:.4f} | "
            f"{row['precision_emergency']:.4f} | "
            f"{row['recall_non_emergency']:.4f} | "
            f"{row['recall_emergency']:.4f}"
        )

    return experiment_rows


def cross_validated_confusion_matrix(model_name, model, X_train, y_train, cv):
    """
    Produces out-of-fold predictions on the training subset and builds a
    confusion matrix without touching the independent test subset.
    """

    y_pred_oof = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        n_jobs=-1,
        method="predict",
    )

    matrix = confusion_matrix(y_train, y_pred_oof)
    print(f"\n{model_name} - out-of-fold confusion matrix (TRAINING DATA ONLY):")
    print(matrix)
    return matrix


# =========================================================
# HYPERPARAMETER TUNING
# =========================================================


def tune_logistic_regression(logistic_model, X_train, y_train, cv, scoring):
    """Optimizes Logistic Regression using only training data and 10-fold CV."""

    param_grid = {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"],
        "classifier__solver": ["liblinear", "lbfgs"],
    }

    grid_search = GridSearchCV(
        estimator=logistic_model,
        param_grid=param_grid,
        scoring=scoring,
        refit="f1_emergency",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
    )

    grid_search.fit(X_train, y_train)

    print("\n" + "=" * 70)
    print("LOGISTIC REGRESSION - HYPERPARAMETER TUNING (TRAINING DATA ONLY)")
    print("=" * 70)

    print("\nBest parameters:")
    print(grid_search.best_params_)

    print("\nBest Emergency F1-score:")
    print(round(grid_search.best_score_, 4))

    best_index = grid_search.best_index_

    print("\nMetrics for best configuration:")
    print("Accuracy:", round(grid_search.cv_results_["mean_test_accuracy"][best_index], 4))
    print(
        "Emergency Precision:",
        round(grid_search.cv_results_["mean_test_precision_emergency"][best_index], 4),
    )
    print(
        "Non-Emergency Precision:",
        round(grid_search.cv_results_["mean_test_precision_non_emergency"][best_index], 4),
    )
    print(
        "Emergency Recall:",
        round(grid_search.cv_results_["mean_test_recall_emergency"][best_index], 4),
    )
    print(
        "Non-Emergency Recall:",
        round(grid_search.cv_results_["mean_test_recall_non_emergency"][best_index], 4),
    )
    print(
        "Emergency F1:",
        round(grid_search.cv_results_["mean_test_f1_emergency"][best_index], 4),
    )
    print(
        "ROC-AUC:",
        round(grid_search.cv_results_["mean_test_roc_auc"][best_index], 4),
    )

    return grid_search.best_estimator_, grid_search


# =========================================================
# FINAL TEST EVALUATION
# =========================================================


def evaluate_final_model(model_name, model, X_test, y_test):
    """
    Evaluates the already finalized model on the independent test subset.
    This function must be called only once, after all model-selection decisions.
    """

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n" + "#" * 70)
    print("FINAL INDEPENDENT TEST EVALUATION")
    print("#" * 70)
    print(model_name)

    print("\nAccuracy:")
    print(round(accuracy, 4))

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Non-Emergency", "Emergency"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    return y_pred


# =========================================================
# MAIN
# =========================================================


def main():
    # -------------------------------------------------
    # LOAD DATA WITH SATURATION AVAILABLE
    # -------------------------------------------------
    X_with_sat, y = prepare_data(include_saturation=True)

    print("Dataset prepared successfully.")
    print("Features shape:", X_with_sat.shape)
    print("Target shape:", y.shape)

    # -------------------------------------------------
    # CREATE THE TRAIN/TEST SPLIT ONCE
    # -------------------------------------------------
    X_train_with_sat, X_test_with_sat, y_train, y_test = train_test_split(
        X_with_sat,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTraining set:", X_train_with_sat.shape)
    print("Test set:", X_test_with_sat.shape)
    print("IMPORTANT: the test set is not used until the final evaluation.")

    cv = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=42,
    )
    scoring = create_scoring()

    # -------------------------------------------------
    # 1. SATURATION EXPERIMENT - TRAINING DATA ONLY
    # -------------------------------------------------
    saturation_experiment(
        X_train_with_sat,
        y_train,
        cv,
        scoring,
    )

    # Based on the experiment described in the thesis, Saturation is excluded.
    X_train = X_train_with_sat.drop(columns=["Saturation"])
    X_test = X_test_with_sat.drop(columns=["Saturation"])

    # -------------------------------------------------
    # 2. MODEL COMPARISON - TRAINING DATA ONLY
    # -------------------------------------------------
    models = build_models(include_saturation=False)

    cv_results = {}
    for model_name, model in models.items():
        cv_results[model_name] = cross_validate_model(
            model_name,
            model,
            X_train,
            y_train,
            cv,
            scoring,
        )

    # Optional replacement for the old Table 3.4.
    # These confusion matrices are based on out-of-fold training predictions,
    # not on the independent test set.
    print("\n" + "#" * 70)
    print("OUT-OF-FOLD CONFUSION MATRICES - TRAINING DATA ONLY")
    print("#" * 70)
    for model_name, model in models.items():
        cross_validated_confusion_matrix(
            model_name,
            model,
            X_train,
            y_train,
            cv,
        )

    # -------------------------------------------------
    # 3. HYPERPARAMETER TUNING - TRAINING DATA ONLY
    # -------------------------------------------------
    logistic_model = models["Logistic Regression"]

    best_logistic_model, logistic_grid_search = tune_logistic_regression(
        logistic_model,
        X_train,
        y_train,
        cv,
        scoring,
    )

    # -------------------------------------------------
    # 4. FINAL EVALUATION - TEST DATA USED ONCE
    # -------------------------------------------------
    final_logistic_pred = evaluate_final_model(
        "Optimized Logistic Regression",
        best_logistic_model,
        X_test,
        y_test,
    )
    evaluate_missing_vitals(
        best_logistic_model,
        X_test,
        y_test,
    )

    def analyze_misclassifications(X_test, y_test, y_pred):
        pred = pd.Series(y_pred, index=y_test.index)

        false_negative_mask = (y_test == 1) & (pred == 0)
        false_positive_mask = (y_test == 0) & (pred == 1)

        true_positive_mask = (y_test == 1) & (pred == 1)
        true_negative_mask = (y_test == 0) & (pred == 0)

        false_negatives = X_test.loc[false_negative_mask]
        false_positives = X_test.loc[false_positive_mask]

        true_positives = X_test.loc[true_positive_mask]
        true_negatives = X_test.loc[true_negative_mask]

        numerical_columns = [
            "Age",
            "NRS_pain",
            "SBP",
            "DBP",
            "HR",
            "RR",
            "BT",
        ]

        categorical_columns = [
            "Sex",
            "Injury",
            "Mental",
            "Pain",
        ]

        print("\n" + "=" * 70)
        print("MISCLASSIFICATION ANALYSIS")
        print("=" * 70)

        # =====================================================
        # FALSE NEGATIVES
        # =====================================================

        print("\n" + "-" * 70)
        print("FALSE NEGATIVES")
        print("Actual: Emergency | Predicted: Non-Emergency")
        print("-" * 70)

        print("Cases:", len(false_negatives))

        print("\nMost common complaints:")
        print(
            false_negatives["Chief_complain"]
            .value_counts(dropna=False)
            .head(15)
        )

        print("\nCategorical characteristics:")

        for column in categorical_columns:
            print(f"\n{column}:")
            print(
                false_negatives[column]
                .value_counts(dropna=False)
            )

        fn_comparison = pd.DataFrame({
            "Correctly detected Emergency":
                true_positives[numerical_columns].median(),

            "Missed Emergency":
                false_negatives[numerical_columns].median(),
        })

        print("\nMedian numerical values:")
        print(fn_comparison)

        # FALSE POSITIVES
        print("\n" + "-" * 70)
        print("FALSE POSITIVES")
        print("Actual: Non-Emergency | Predicted: Emergency")
        print("-" * 70)

        print("Cases:", len(false_positives))

        print("\nMost common complaints:")
        print(
            false_positives["Chief_complain"]
            .value_counts(dropna=False)
            .head(15)
        )

        print("\nCategorical characteristics:")

        for column in categorical_columns:
            print(f"\n{column}:")
            print(
                false_positives[column]
                .value_counts(dropna=False)
            )

        fp_comparison = pd.DataFrame({
            "Correctly detected Non-Emergency":
                true_negatives[numerical_columns].median(),

            "Incorrectly classified as Emergency":
                false_positives[numerical_columns].median(),
        })

        print("\nMedian numerical values:")
        print(fp_comparison)

    analyze_misclassifications(
        X_test,
        y_test,
        final_logistic_pred,
    )

    # -------------------------------------------------
    # SAVE FINAL MODEL
    # -------------------------------------------------
    model_dir = Path(__file__).resolve().parent.parent / "models"
    model_dir.mkdir(exist_ok=True)

    model_path = model_dir / "urgency_model.joblib"
    joblib.dump(best_logistic_model, model_path)

    print(f"\nFinal model saved to: {model_path}")




if __name__ == "__main__":
    main()

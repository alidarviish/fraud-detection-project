import json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data_prep import load_data, explore_data, remove_duplicates, split_data, scale_data

DATA_PATH = "../data/creditcard.csv"


def evaluate_model(model, X_test, y_test, y_pred=None):
    y_prob = model.predict_proba(X_test)[:, 1]

    if y_pred is None:
        y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    pr_auc = average_precision_score(y_test, y_prob)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("PR-AUC:", pr_auc)
    print("Confusion Matrix:")
    print(matrix)

    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)

    return precisions, recalls, thresholds


def find_best_recall_then_f1(precisions, recalls, thresholds, min_recall=0.80):
    best_f1 = 0
    best_threshold = 0
    best_precision = 0
    best_recall = 0

    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if r >= min_recall:
            if p + r > 0:
                f1 = 2 * p * r / (p + r)
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = t
                    best_precision = p
                    best_recall = r

    print("threshold:", best_threshold)
    print("precision:", best_precision)
    print("recall:", best_recall)
    print("f1:", best_f1)

    return best_threshold


def find_best_precision_then_recall(precisions, recalls, thresholds, min_precision=0.85):
    best_recall = 0
    best_threshold = 0
    best_precision = 0

    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if p >= min_precision:
            if r > best_recall:
                best_recall = r
                best_threshold = t
                best_precision = p

    f1 = 0
    if best_precision + best_recall > 0:
        f1 = 2 * best_precision * best_recall / (best_precision + best_recall)

    print("threshold:", best_threshold)
    print("precision:", best_precision)
    print("recall:", best_recall)
    print("f1:", f1)

    return best_threshold


def run_cross_validation(X_train, y_train):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    knn_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5)),
    ])

    dt_pipeline = Pipeline([
        ("model", DecisionTreeClassifier(random_state=42)),
    ])

    cv_models = {
        "Logistic Regression": lr_pipeline,
        "KNN": knn_pipeline,
        "Decision Tree": dt_pipeline,
    }

    for name, pipeline in cv_models.items():
        scores = cross_validate(pipeline, X_train, y_train, cv=skf, scoring=["precision", "recall", "f1"])
        print()
        print(name)
        print("Mean Precision:", np.mean(scores["test_precision"]))
        print("Mean Recall:", np.mean(scores["test_recall"]))
        print("Mean F1:", np.mean(scores["test_f1"]))


def run_scaling_experiment(X_train, X_test, y_train, y_test):
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train, y_train)
    evaluate_model(knn_model, X_test, y_test)


def run_depth_experiment(X_train, X_test, y_train, y_test):
    depths = [2, 5, 10, None]
    for depth in depths:
        print()
        print("max_depth =", depth)
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        train_f1 = f1_score(y_train, train_pred)
        print("Train F1:", train_f1)

        evaluate_model(model, X_test, y_test)


def run_threshold_experiment(lr_model, X_test_scaled, y_test):
    thresholds = [0.3, 0.5, 0.7]
    probabilities = lr_model.predict_proba(X_test_scaled)[:, 1]

    for threshold in thresholds:
        print()
        print("threshold =", threshold)
        y_pred = (probabilities >= threshold).astype(int)
        evaluate_model(lr_model, X_test_scaled, y_test, y_pred=y_pred)


def run_stacking_experiment(X_train, y_train, X_test, y_test):
    X_train_fit, X_val, y_train_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=42
    )

    scale_pos_weight = (y_train_fit == 0).sum() / (y_train_fit == 1).sum()

    base_models = [
        ("xgb", XGBClassifier(random_state=42, scale_pos_weight=scale_pos_weight, eval_metric="logloss", n_jobs=-1)),
        ("rf", RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1)),
        ("lr", LogisticRegression(random_state=42, class_weight="balanced", max_iter=1000)),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ]
    stack_model = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=3,
        n_jobs=-1,
    )
    stack_model.fit(X_train_fit, y_train_fit)

    print("--- Validation (used only to choose the threshold) ---")
    precisions, recalls, thresholds = evaluate_model(stack_model, X_val, y_val)

    print()
    print("Candidate A: recall >= 0.80, maximize F1")
    threshold_a = find_best_recall_then_f1(precisions, recalls, thresholds, min_recall=0.80)

    print()
    print("Candidate B: precision >= 0.85, maximize recall")
    threshold_b = find_best_precision_then_recall(precisions, recalls, thresholds, min_precision=0.85)

    print()
    print("Candidate C: precision >= 0.75, maximize recall")
    threshold_c = find_best_precision_then_recall(precisions, recalls, thresholds, min_precision=0.75)

    test_probabilities = stack_model.predict_proba(X_test)[:, 1]

    print()
    print("--- Test, Candidate A (touched once) ---")
    y_pred_a = (test_probabilities >= threshold_a).astype(int)
    evaluate_model(stack_model, X_test, y_test, y_pred=y_pred_a)

    print()
    print("--- Test, Candidate B (touched once) ---")
    y_pred_b = (test_probabilities >= threshold_b).astype(int)
    evaluate_model(stack_model, X_test, y_test, y_pred=y_pred_b)

    print()
    print("--- Test, Candidate C (touched once) ---")
    y_pred_c = (test_probabilities >= threshold_c).astype(int)
    evaluate_model(stack_model, X_test, y_test, y_pred=y_pred_c)

    print()
    print("Final choice: Candidate B (best balance of Recall gain vs. Precision/F1 cost)")

    return stack_model, threshold_b


def save_final_model(model, scaler, feature_names, threshold):
    joblib.dump(model, "../models/model.pkl")
    joblib.dump(scaler, "../models/scaler.pkl")

    metadata = {
        "threshold": threshold,
        "feature_order": feature_names,
    }
    with open("../models/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Model saved to models/model.pkl")
    print("Scaler saved to models/scaler.pkl")
    print("Metadata saved to models/model_metadata.json")


def main():
    df = load_data(DATA_PATH)
    explore_data(df)
    df = remove_duplicates(df)
    X_train, X_test, y_train, y_test = split_data(df)
    print()
    print("Train set size:", X_train.shape)
    print("Test set size:", X_test.shape)
    X_train_scaled, X_test_scaled, scaler = scale_data(X_train, X_test)
    print("Scaling done.")

    print()
    print("=== Logistic Regression ===")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    evaluate_model(lr_model, X_test_scaled, y_test)

    print()
    print("=== KNN (with scaling) ===")
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_scaled, y_train)
    evaluate_model(knn_model, X_test_scaled, y_test)

    print()
    print("=== Decision Tree ===")
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    evaluate_model(dt_model, X_test, y_test)

    print()
    print("=== 5-Fold Cross Validation ===")
    run_cross_validation(X_train, y_train)

    print()
    print("=== Experiment 1: KNN without scaling ===")
    run_scaling_experiment(X_train, X_test, y_train, y_test)

    print()
    print("=== Experiment 2: Decision Tree max_depth ===")
    run_depth_experiment(X_train, X_test, y_train, y_test)

    print()
    print("=== Experiment 3: Classification Threshold (Logistic Regression) ===")
    run_threshold_experiment(lr_model, X_test_scaled, y_test)

    print()
    print("=== Final Model: Stacking Ensemble (XGBoost + Random Forest + Logistic Regression + KNN) ===")
    stack_model, stack_threshold = run_stacking_experiment(X_train_scaled, y_train, X_test_scaled, y_test)

    print()
    print("=== Saving Final Model: Stacking Ensemble, threshold =", stack_threshold, "===")
    feature_names = list(X_train.columns)
    save_final_model(stack_model, scaler, feature_names, stack_threshold)


if __name__ == "__main__":
    main()
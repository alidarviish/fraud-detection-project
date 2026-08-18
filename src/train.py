import json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import load_data, explore_data, remove_duplicates, split_data, scale_data

DATA_PATH = "../data/creditcard.csv"
FINAL_THRESHOLD = 0.3


def evaluate_model(y_test, y_pred):
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Confusion Matrix:")
    print(matrix)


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
    y_pred = knn_model.predict(X_test)
    evaluate_model(y_test, y_pred)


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

        test_pred = model.predict(X_test)
        evaluate_model(y_test, test_pred)


def run_threshold_experiment(lr_model, X_test_scaled, y_test):
    thresholds = [0.3, 0.5, 0.7]
    probabilities = lr_model.predict_proba(X_test_scaled)[:, 1]

    for threshold in thresholds:
        print()
        print("threshold =", threshold)
        y_pred = (probabilities >= threshold).astype(int)
        evaluate_model(y_test, y_pred)
        
def run_stacking_experiment(X_train, X_test, y_train, y_test):
    base_models = [
        ("hgb", HistGradientBoostingClassifier(random_state=42, class_weight="balanced")),
        ("rf", RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1)),
        ("lr", LogisticRegression(random_state=42, class_weight="balanced", max_iter=1000)),
    ]
    stack_model = StackingClassifier(
        estimators=base_models,
        final_estimator=LogisticRegression(class_weight="balanced"),
        cv=3,
        n_jobs=-1,
    )
    stack_model.fit(X_train, y_train)

    probabilities = stack_model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, probabilities)

    best_precision = 0
    best_threshold = 0
    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if r >= 0.80 and p >= best_precision:
            best_precision = p
            best_threshold = t

    print("Chosen threshold:", best_threshold)
    y_pred = (probabilities >= best_threshold).astype(int)
    evaluate_model(y_test, y_pred)

    return stack_model, best_threshold


def save_final_model(lr_model, scaler, feature_names, threshold):
    joblib.dump(lr_model, "../models/model.pkl")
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
    lr_pred = lr_model.predict(X_test_scaled)
    evaluate_model(y_test, lr_pred)

    print()
    print("=== KNN (with scaling) ===")
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train_scaled, y_train)
    knn_pred = knn_model.predict(X_test_scaled)
    evaluate_model(y_test, knn_pred)

    print()
    print("=== Decision Tree ===")
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    dt_pred = dt_model.predict(X_test)
    evaluate_model(y_test, dt_pred)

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
    print("=== Experiment 3: Classification Threshold (Logistic Regression) ===")
    run_threshold_experiment(lr_model, X_test_scaled, y_test)

    print()
    print("=== Extra Experiment: Stacking Ensemble ===")
    stack_model, stack_threshold = run_stacking_experiment(X_train_scaled, X_test_scaled, y_train, y_test)

    print()
    print("=== Saving Final Model: Stacking Ensemble, threshold =", stack_threshold, "===")
    feature_names = list(X_train.columns)
    save_final_model(stack_model, scaler, feature_names, stack_threshold)


if __name__ == "__main__":
    main()
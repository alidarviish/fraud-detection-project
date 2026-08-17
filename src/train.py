from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from data_prep import load_data, explore_data, remove_duplicates, split_data, scale_data

DATA_PATH = "../data/creditcard.csv"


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
    print("=== KNN ===")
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


if __name__ == "__main__":
    main()
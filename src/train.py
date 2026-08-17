from data_prep import load_data, explore_data, remove_duplicates, split_data, scale_data

DATA_PATH = "../data/creditcard.csv"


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


if __name__ == "__main__":
    main()
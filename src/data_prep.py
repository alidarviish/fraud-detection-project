import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    return df


def explore_data(df):
    print("Number of rows and columns:", df.shape)
    print()
    print("Missing values per column:")
    print(df.isnull().sum())
    print()
    print("Target class distribution:")
    print(df["Class"].value_counts())


def remove_duplicates(df):
    n_before = len(df)
    df_clean = df.drop_duplicates()
    n_after = len(df_clean)
    print(f"Duplicate rows removed: {n_before - n_after}")
    return df_clean


def split_data(df):
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    return X_train, X_test, y_train, y_test


def scale_data(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
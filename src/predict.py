import json
import joblib
import pandas as pd

MODEL_PATH = "../models/model.pkl"
SCALER_PATH = "../models/scaler.pkl"
METADATA_PATH = "../models/model_metadata.json"
INPUT_PATH = "../input.json"


def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(METADATA_PATH) as f:
        metadata = json.load(f)
    return model, scaler, metadata


def predict(record, model, scaler, metadata):
    feature_order = metadata["feature_order"]
    threshold = metadata["threshold"]

    values = [record[feature] for feature in feature_order]
    row = pd.DataFrame([values], columns=feature_order)
    row_scaled = scaler.transform(row)

    fraud_probability = model.predict_proba(row_scaled)[0, 1]
    is_fraud = fraud_probability >= threshold
    class_probability = fraud_probability if is_fraud else 1 - fraud_probability

    result = {
        "prediction": "Fraud" if is_fraud else "Legitimate",
        "class_id": int(is_fraud),
        "probability": round(float(class_probability), 6),
        "threshold": threshold,
        "status": "success",
    }
    return result


def main():
    with open(INPUT_PATH) as f:
        data = json.load(f)

    records = data if isinstance(data, list) else [data]

    model, scaler, metadata = load_model()
    results = [predict(record, model, scaler, metadata) for record in records]

    if len(results) == 1:
        print(json.dumps(results[0], indent=2))
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
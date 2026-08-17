import json
import sys
import joblib
import pandas as pd

MODEL_PATH = "../models/model.pkl"
SCALER_PATH = "../models/scaler.pkl"
METADATA_PATH = "../models/model_metadata.json"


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

    probability = model.predict_proba(row_scaled)[0, 1]
    is_fraud = probability >= threshold

    result = {
        "prediction": "Fraud" if is_fraud else "Legitimate",
        "class_id": int(is_fraud),
        "probability": round(float(probability), 6),
        "threshold": threshold,
        "status": "success",
    }
    return result


def main():
    input_path = sys.argv[1]
    with open(input_path) as f:
        record = json.load(f)

    model, scaler, metadata = load_model()
    result = predict(record, model, scaler, metadata)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
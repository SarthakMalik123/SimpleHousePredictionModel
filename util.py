import json
import pickle
from pathlib import Path


_MODEL = None
_DATA_COLUMNS = None
_LOCATIONS = None
_ARTIFACT_ERROR = None

_SERVER_DIR = Path(__file__).resolve().parent


def load_saved_artifacts():
    global _MODEL, _DATA_COLUMNS, _LOCATIONS, _ARTIFACT_ERROR

    if _MODEL is not None:
        return

    artifact_dir = _SERVER_DIR / "artifacts"
    column_paths = [
        artifact_dir / "columns.json",
        _SERVER_DIR / "columns.json",
    ]
    model_paths = [
        artifact_dir / "banglore_home_prices_model.pickle",
        artifact_dir / "bengaluru_home_prices_model.pickle",
        _SERVER_DIR / "banglore_home_prices_model.pickle",
    ]

    column_path = next((path for path in column_paths if path.is_file()), None)
    model_path = next((path for path in model_paths if path.is_file()), None)

    if column_path is None or model_path is None:
        missing = []
        if column_path is None:
            missing.append("columns.json")
        if model_path is None:
            missing.append("model pickle")
        _ARTIFACT_ERROR = "Missing prediction artifacts: " + ", ".join(missing)
        print("Warning:", _ARTIFACT_ERROR)
        return

    try:
        with column_path.open("r", encoding="utf-8") as file:
            data_columns = json.load(file)

        with model_path.open("rb") as file:
            model = pickle.load(file)

        columns = data_columns.get("data_columns", [])
        if not columns:
            raise ValueError("columns.json does not contain data_columns")

        _DATA_COLUMNS = columns
        _LOCATIONS = columns[3:]
        _MODEL = model
        _ARTIFACT_ERROR = None
    except Exception as exc:
        _ARTIFACT_ERROR = f"Could not load prediction artifacts: {exc}"
        print("Warning:", _ARTIFACT_ERROR)


def get_location_names():
    load_saved_artifacts()
    return list(_LOCATIONS or [])


def get_estimated_price(location, total_sqft, bhk, bath):
    load_saved_artifacts()
    if _MODEL is None or _DATA_COLUMNS is None:
        raise RuntimeError(_ARTIFACT_ERROR or "Prediction model is unavailable")

    try:
        import numpy as np
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Prediction dependencies are unavailable") from exc

    features = np.zeros(len(_DATA_COLUMNS))
    features[0] = total_sqft
    features[1] = bath
    features[2] = bhk

    location_key = str(location).strip().lower()
    for index, column in enumerate(_DATA_COLUMNS):
        if str(column).strip().lower() == location_key:
            features[index] = 1
            break

    frame = pd.DataFrame([features], columns=_DATA_COLUMNS)
    prediction = float(_MODEL.predict(frame)[0])
    if prediction != prediction:
        raise RuntimeError("The prediction model returned an invalid result")
    return prediction

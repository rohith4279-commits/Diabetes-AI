import logging
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
PRIMARY_MODEL_FILENAME = os.getenv("MODEL_FILENAME", "diabetes_model.pkl")
UPLOAD_FOLDER = os.getenv("UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
TRUST_PROXY = os.getenv("TRUST_PROXY", "1") == "1"

FEATURE_COLUMNS = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "smoking_history",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]

NUMERIC_COLUMNS = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]

ALLOWED_EXTENSIONS = {"csv", "xlsx"}
DEFAULT_SECRET_PLACEHOLDER = "change-this-in-production"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", DEFAULT_SECRET_PLACEHOLDER)
app.config["JSON_SORT_KEYS"] = False

if TRUST_PROXY:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # type: ignore[assignment]

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("diabetes-app")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def load_model() -> Tuple[Optional[Any], Optional[str]]:
    primary = os.path.join(MODEL_DIR, PRIMARY_MODEL_FILENAME)
    candidates = [primary]

    for filename in sorted(os.listdir(MODEL_DIR)):
        if filename.endswith(".pkl") and filename != PRIMARY_MODEL_FILENAME:
            candidates.append(os.path.join(MODEL_DIR, filename))

    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            loaded_model = joblib.load(path)
            return loaded_model, path
        except Exception as exc:
            logger.warning("Skipping invalid model file %s: %s", path, exc)

    return None, None


model, model_path = load_model()
if model_path:
    logger.info("Model loaded from %s", model_path)
else:
    logger.error("No valid .pkl model found in %s", MODEL_DIR)

if APP_ENV == "production" and app.config["SECRET_KEY"] == DEFAULT_SECRET_PLACEHOLDER:
    logger.warning("Using default FLASK_SECRET_KEY in production. Set FLASK_SECRET_KEY in Render environment variables.")


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_and_prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    features = df[FEATURE_COLUMNS].copy()

    for col in ["gender", "smoking_history"]:
        features[col] = features[col].astype(str).str.strip()

    for col in NUMERIC_COLUMNS:
        features[col] = pd.to_numeric(features[col], errors="coerce")

    if features[NUMERIC_COLUMNS].isnull().any().any():
        raise ValueError("One or more numeric fields contain invalid or missing values.")

    if ((features["age"] < 0) | (features["age"] > 120)).any():
        raise ValueError("Age must be between 0 and 120.")

    if ((features["bmi"] < 10) | (features["bmi"] > 80)).any():
        raise ValueError("BMI must be between 10 and 80.")

    if ((features["HbA1c_level"] < 3) | (features["HbA1c_level"] > 20)).any():
        raise ValueError("HbA1c level must be between 3 and 20.")

    if ((features["blood_glucose_level"] < 40) | (features["blood_glucose_level"] > 500)).any():
        raise ValueError("Blood glucose level must be between 40 and 500.")

    for col in ["hypertension", "heart_disease"]:
        if not features[col].isin([0, 1]).all():
            raise ValueError(f"{col} must be 0 or 1.")

    return features


def normalize_categories_for_common_training_formats(features: pd.DataFrame) -> pd.DataFrame:
    normalized = features.copy()

    gender_map = {
        "male": "Male",
        "female": "Female",
        "other": "Other",
    }
    smoking_map = {
        "no info": "No Info",
        "not current": "not current",
        "current": "current",
        "ever": "ever",
        "former": "former",
        "never": "never",
    }

    normalized["gender"] = (
        normalized["gender"]
        .astype(str)
        .str.strip()
        .apply(lambda x: gender_map.get(x.lower(), x))
    )
    normalized["smoking_history"] = (
        normalized["smoking_history"]
        .astype(str)
        .str.strip()
        .apply(lambda x: smoking_map.get(x.lower(), x))
    )
    return normalized


def build_results(
    predictions: List[int],
    probabilities: List[float],
    patient_ids: Optional[List[Any]],
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    for idx, pred in enumerate(predictions):
        label = "Diabetic" if int(pred) == 1 else "Not Diabetic"
        patient_id = patient_ids[idx] if patient_ids is not None else None

        results.append(
            {
                "patient_id": patient_id,
                "prediction": label,
                "confidence": round(float(probabilities[idx]) * 100, 2),
            }
        )

    return results


def run_prediction(df: pd.DataFrame) -> Dict[str, Any]:
    if model is None:
        raise RuntimeError("Model is not loaded. Please verify files in models/ directory.")

    ordered = df.reset_index(drop=True).copy()
    ordered["_row_idx"] = range(len(ordered))

    patient_ids: Optional[List[Any]] = None
    if "patient_id" in ordered.columns:
        patient_ids = ordered["patient_id"].tolist()

    features = validate_and_prepare_features(ordered)

    try:
        preds = model.predict(features)
        probas = model.predict_proba(features)
    except ValueError as exc:
        if "Found unknown categories" not in str(exc):
            raise
        fallback_features = normalize_categories_for_common_training_formats(features)
        preds = model.predict(fallback_features)
        probas = model.predict_proba(fallback_features)

    conf_scores: List[float] = []
    for idx, pred in enumerate(preds):
        pred_class = int(pred)
        if len(probas.shape) == 2 and pred_class < probas.shape[1]:
            conf_scores.append(float(probas[idx][pred_class]))
        elif len(probas.shape) == 2:
            conf_scores.append(float(max(probas[idx])))
        else:
            conf_scores.append(float(probas[idx]))

    sorted_rows = ordered.sort_values("_row_idx")
    ordered_indices = sorted_rows.index.tolist()

    sorted_preds = [int(preds[i]) for i in ordered_indices]
    sorted_conf = [float(conf_scores[i]) for i in ordered_indices]
    sorted_patient_ids = [patient_ids[i] for i in ordered_indices] if patient_ids is not None else None

    results = build_results(
        predictions=sorted_preds,
        probabilities=sorted_conf,
        patient_ids=sorted_patient_ids,
    )

    return {
        "success": True,
        "records_processed": int(len(results)),
        "results": results,
    }


def read_uploaded_file(path: str, extension: str) -> pd.DataFrame:
    if extension == "csv":
        return pd.read_csv(path)
    if extension == "xlsx":
        return pd.read_excel(path)
    raise ValueError("Unsupported file type.")


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({"success": False, "error": "File too large. Maximum size is 10MB."}), 413


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/healthz", methods=["GET"])
def healthz():
    return (
        jsonify(
            {
                "status": "ok" if model is not None else "degraded",
                "model_loaded": model is not None,
                "model_file": os.path.basename(model_path) if model_path else None,
                "environment": APP_ENV,
            }
        ),
        200 if model is not None else 503,
    )


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        if request.files and "file" in request.files:
            file = request.files["file"]
            if not file or file.filename == "":
                return jsonify({"success": False, "error": "No file selected."}), 400

            if not allowed_file(file.filename):
                return jsonify({"success": False, "error": "Invalid file type. Use CSV or XLSX."}), 400

            filename = secure_filename(file.filename)
            extension = filename.rsplit(".", 1)[1].lower()
            temp_name = f"{uuid.uuid4().hex}_{filename}"
            temp_path = os.path.join(app.config["UPLOAD_FOLDER"], temp_name)

            try:
                file.save(temp_path)
                data = read_uploaded_file(temp_path, extension)
                if data.empty:
                    return jsonify({"success": False, "error": "Uploaded file is empty."}), 400

                response = run_prediction(data)
                return jsonify(response), 200
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"success": False, "error": "Provide JSON body or file upload."}), 400

        if isinstance(payload, dict):
            records = [payload]
        elif isinstance(payload, list):
            records = payload
        else:
            return jsonify({"success": False, "error": "Invalid JSON format."}), 400

        data = pd.DataFrame(records)
        if data.empty:
            return jsonify({"success": False, "error": "No input records found."}), 400

        response = run_prediction(data)
        return jsonify(response), 200

    except ValueError as exc:
        logger.warning("Validation error: %s", exc)
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Prediction error: %s", exc)
        return jsonify({"success": False, "error": "Internal server error."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

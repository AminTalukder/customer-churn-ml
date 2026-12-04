
import joblib
import pandas as pd
from pathlib import Path


# Locate project files
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "logistic_regression.joblib"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.joblib"


def sample_customer():
    """Return a sample customer with all required input features."""

    return pd.DataFrame([{
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 170.0
    }])


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_preprocessor_file_exists():
    assert PREPROCESSOR_PATH.exists()


def test_preprocessing_output():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    customer = sample_customer()

    transformed = preprocessor.transform(customer)

    assert transformed.shape[0] == 1
    assert transformed.shape[1] == model.n_features_in_


def test_model_prediction():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    customer = sample_customer()
    transformed = pd.DataFrame(
    preprocessor.transform(customer),
    columns=preprocessor.get_feature_names_out()
)

    prediction = model.predict(transformed)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1]


def test_prediction_probability():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    customer = sample_customer()
    transformed = pd.DataFrame(
    preprocessor.transform(customer),
    columns=preprocessor.get_feature_names_out()
)

    probability = model.predict_proba(transformed)[0][1]

    assert 0 <= probability <= 1

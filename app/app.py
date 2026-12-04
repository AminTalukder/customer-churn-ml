
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "logistic_regression.joblib"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.joblib"


# --------------------------------------------------
# 2. LOAD TRAINED MODEL AND PREPROCESSOR
# --------------------------------------------------

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


# --------------------------------------------------
# 3. APP DESIGN
# --------------------------------------------------

st.title("📊 Customer Churn Prediction")
st.write(
    "Predict whether a telecommunications customer "
    "is likely to leave the company."
)

st.divider()

st.subheader("Enter Customer Information")

st.info(
    "Fill in the customer details below and click "
    "'Predict Churn' to generate a prediction."
)


# --------------------------------------------------
# 4. CUSTOMER INPUT FORM
# --------------------------------------------------

with st.form("customer_input_form"):

    st.subheader("Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"]
        )

    with col2:
        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

    st.divider()

    st.subheader("Phone and Internet Services")

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    st.subheader("Account and Billing Information")

    col1, col2 = st.columns(2)

    with col1:
        contract = st.selectbox(
            "Contract Type",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    with col2:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=1.0
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Churn",
        use_container_width=True
    )


# --------------------------------------------------
# 5. MAKE PREDICTION
# --------------------------------------------------

if submitted:

    try:
        model, preprocessor = load_artifacts()

        customer_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        # Apply the same preprocessing used during training
        processed_data = preprocessor.transform(customer_data)

        # Generate prediction and probability
        prediction = model.predict(processed_data)[0]
        churn_probability = model.predict_proba(
            processed_data
        )[0][1]

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.error("⚠️ High Churn Risk")
                st.write(
                    "The model predicts that this customer "
                    "is likely to leave."
                )
            else:
                st.success("✅ Low Churn Risk")
                st.write(
                    "The model predicts that this customer "
                    "is likely to stay."
                )

        with col2:
            st.metric(
                "Churn Probability",
                f"{churn_probability:.1%}"
            )

        st.progress(float(churn_probability))
        # Retention recommendation
        st.subheader("💡 Retention Recommendation")

        if churn_probability >= 0.70:
            st.warning(
                "High priority: Consider contacting this "
                "customer with a personalized retention offer."
            )

        elif churn_probability >= 0.40:
            st.info(
                "Medium priority: Monitor customer satisfaction "
                "and consider proactive engagement."
            )

        else:
            st.success(
                "Low priority: Continue regular customer "
                "engagement and service monitoring."
            )

        st.caption(
            "Probability is the model's estimated likelihood "
            "of churn, not a guarantee of customer behavior."
        )

    except FileNotFoundError:
        st.error(
            "Model files were not found. Please check that "
            "the trained model and preprocessor exist in "
            "the project's models folder."
        )

    except Exception as error:
        st.error(f"An error occurred: {error}")


# --------------------------------------------------
# 6. FOOTER
# --------------------------------------------------

st.divider()


# Sidebar
with st.sidebar:
    st.title("📊 Churn Analytics")

    st.write("Customer Churn Prediction System")

    st.divider()

    st.subheader("About the Project")

    st.write(
        "This application uses machine learning "
        "to predict customer churn in the "
        "telecommunications industry."
    )

    st.subheader("Selected Model")

    st.success("Logistic Regression")

    st.caption(
        "Trained using the IBM Telco Customer "
        "Churn dataset."
    )

    st.divider()

    st.caption("Built with Python, Scikit-learn and Streamlit")
st.caption(
    "Customer Churn Prediction | Machine Learning Portfolio Project"
)

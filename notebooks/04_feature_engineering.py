
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


# ==========================================
# 1. LOAD CLEANED DATASET
# ==========================================

df = pd.read_csv("data/processed/cleaned_customer_churn.csv")

print("Original dataset shape:", df.shape)


# ==========================================
# 2. REMOVE CUSTOMER ID
# ==========================================

df = df.drop(columns=["customerID"])

print("Shape after removing customerID:", df.shape)


# ==========================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("\nTarget distribution:")
print(y.value_counts())


# ==========================================
# 4. IDENTIFY COLUMN TYPES
# ==========================================

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

print("\nCategorical columns:", categorical_columns)
print("\nNumerical columns:", numerical_columns)


# ==========================================
# 5. SPLIT DATA INTO TRAINING AND TESTING
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 6. CREATE PREPROCESSING PIPELINE
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_columns
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="if_binary"
            ),
            categorical_columns
        )
    ]
)


# ==========================================
# 7. FIT ON TRAINING DATA AND TRANSFORM
# ==========================================

X_train_encoded = preprocessor.fit_transform(X_train)

X_test_encoded = preprocessor.transform(X_test)


# ==========================================
# 8. GET ENCODED FEATURE NAMES
# ==========================================

feature_names = preprocessor.get_feature_names_out()

if hasattr(X_train_encoded, "toarray"):
    X_train_encoded = X_train_encoded.toarray()

if hasattr(X_test_encoded, "toarray"):
    X_test_encoded = X_test_encoded.toarray()


# ==========================================
# 9. CREATE PROCESSED DATAFRAMES
# ==========================================

X_train_df = pd.DataFrame(
    X_train_encoded,
    columns=feature_names
)

X_test_df = pd.DataFrame(
    X_test_encoded,
    columns=feature_names
)

X_train_df["Churn"] = y_train.reset_index(drop=True)

X_test_df["Churn"] = y_test.reset_index(drop=True)


# ==========================================
# 10. SAVE PROCESSED DATASETS
# ==========================================

X_train_df.to_csv(
    "data/processed/train_encoded.csv",
    index=False
)

X_test_df.to_csv(
    "data/processed/test_encoded.csv",
    index=False
)


# ==========================================
# 11. SAVE PREPROCESSOR
# ==========================================

joblib.dump(
    preprocessor,
    "models/preprocessor.joblib"
)


# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n========== FEATURE ENGINEERING COMPLETE ==========")

print("Training dataset shape:", X_train_df.shape)
print("Testing dataset shape:", X_test_df.shape)

print("Number of encoded features:", len(feature_names))

print("\nTraining target distribution:")
print(X_train_df["Churn"].value_counts())

print("\nTesting target distribution:")
print(X_test_df["Churn"].value_counts())

print("\nSaved files:")
print("data/processed/train_encoded.csv")
print("data/processed/test_encoded.csv")
print("models/preprocessor.joblib")


import pandas as pd

# Load the original dataset
df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

# Display the first five rows
print("\n--- FIRST FIVE ROWS ---")
print(df.head())

# Display dataset dimensions
print("\n--- DATASET SHAPE ---")
print(df.shape)

# Display column data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Check duplicate rows
print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

# Check empty or whitespace-only values in text columns
print("\n--- EMPTY TEXT VALUES ---")
for column in df.select_dtypes(include="object").columns:
    empty_count = df[column].astype(str).str.strip().eq("").sum()
    if empty_count > 0:
        print(f"{column}: {empty_count}")

# Inspect rows with empty TotalCharges
print("\n--- ROWS WITH EMPTY TOTAL CHARGES ---")

empty_total_charges = df[
    df["TotalCharges"].astype(str).str.strip().eq("")
]

print(empty_total_charges[
    ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
])

print("\nNumber of affected records:", len(empty_total_charges))


# Convert TotalCharges to numeric
# Blank spaces will automatically become NaN
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip(),
    errors="coerce"
)


# Fill missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Verify missing values are handled
print("\n--- MISSING TOTALCHARGES AFTER FILLING ---")
print(df["TotalCharges"].isnull().sum())

# Verify the dataset shape
print("\n--- DATASET SHAPE AFTER CLEANING ---")
print(df.shape)

# Check the previously affected records
print("\n--- CHECK ZERO-TENURE CUSTOMERS ---")
print(
    df.loc[
        df["tenure"] == 0,
        ["tenure", "MonthlyCharges", "TotalCharges"]
    ].head(15)
)


print("\n--- TOTALCHARGES DATA TYPE AFTER CONVERSION ---")
print(df["TotalCharges"].dtype)

print("\n--- MISSING TOTALCHARGES AFTER CONVERSION ---")
print(df["TotalCharges"].isnull().sum())


# Final data quality checks

print("\n--- FINAL MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- FINAL DUPLICATE ROWS ---")
print(df.duplicated().sum())

print("\n--- FINAL DATA TYPES ---")
print(df.dtypes)

print("\n--- FINAL DATASET SHAPE ---")
print(df.shape)

print("\n--- TOTALCHARGES SUMMARY ---")
print(df["TotalCharges"].describe())



# Save cleaned dataset
output_path = "data/processed/cleaned_customer_churn.csv"

df.to_csv(output_path, index=False)

print("\n--- CLEANED DATASET SAVED ---")
print(output_path)

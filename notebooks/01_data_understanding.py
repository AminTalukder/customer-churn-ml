
# ==========================================
# CUSTOMER CHURN PROJECT
# Step 3: Understanding the Dataset
# ==========================================

import pandas as pd

# 1. Define dataset location
file_path = "data/raw/Telco-Customer-Churn.csv"

# 2. Load the CSV dataset
df = pd.read_csv(file_path)

# 3. Display first 5 rows
print("\n FIRST FIVE ROWS")
print(df.head())

# 4. Display dataset dimensions
print("\n DATASET SHAPE")
print(df.shape)

# 5. Display all column names
print("\n COLUMN NAMES")
print(df.columns.tolist())

# 6. Display data types
print("\n DATA TYPES")
print(df.dtypes)

# 7. Display dataset information
print("\n DATASET INFORMATION")
df.info()

# 8. Check missing values
print("\n MISSING VALUES")
print(df.isnull().sum())

# 9. Check duplicate rows
print("\n DUPLICATE ROWS")
print(df.duplicated().sum())

# 10. Check churn distribution
print("\n CHURN DISTRIBUTION")
print(df["Churn"].value_counts())

print("\n DATASET LOADED SUCCESSFULLY!")

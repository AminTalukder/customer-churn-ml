
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/Telco-Customer-Churn.csv")

# Display basic information
print("Dataset shape:", df.shape)

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe(include="all").T)

# Configure visualization style
sns.set_theme(style="whitegrid")

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check blank TotalCharges
print("\nBlank TotalCharges:")
print((df["TotalCharges"].astype(str).str.strip() == "").sum())

# Duplicate records
print("\nDuplicate rows:", df.duplicated().sum())

# Unique customer IDs
print("\nUnique customers:", df["customerID"].nunique())

# Churn counts
print("\nChurn counts:")
print(df["Churn"].value_counts())

# Churn percentages
print("\nChurn percentages:")
print(df["Churn"].value_counts(normalize=True) * 100)

# Visualize churn distribution
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Churn",
    hue="Churn",
    palette="Set2",
    legend=False
)

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=30,
    kde=True,
    multiple="stack"
)

plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges",
    hue="Churn",
    palette="Set2",
    legend=False
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Monthly Charges")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn",
    palette="Set2"
)

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

# Select numerical columns
numerical_df = df.select_dtypes(include="number")

# Calculate correlation
correlation = numerical_df.corr()

# Plot heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Numerical Feature Correlation Heatmap")

plt.tight_layout()
plt.show()

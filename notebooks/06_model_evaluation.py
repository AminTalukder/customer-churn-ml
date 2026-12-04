
import pandas as pd
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# Load test dataset
test_df = pd.read_csv("data/processed/test_encoded.csv")

X_test = test_df.drop(columns=["Churn"])
y_test = test_df["Churn"]

# Models to evaluate
model_names = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "xgboost"
]

# Create output directory
import os
os.makedirs("docs/evaluation", exist_ok=True)

# Store ROC information
plt.figure(figsize=(9, 7))

for model_name in model_names:

    print("\n" + "=" * 55)
    print(model_name.upper())
    print("=" * 55)

    # Load model
    model = joblib.load(
        f"models/{model_name}.joblib"
    )

    # Predictions
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    # Classification report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Churn", "Churn"],
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        f"docs/evaluation/{model_name}_confusion_matrix.png"
    )

    plt.close()

    # ROC curve
    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(1)
    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {roc_auc:.3f})"
    )

# Final ROC curve
plt.figure(1)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.tight_layout()

plt.savefig(
    "docs/evaluation/roc_curve_comparison.png"
)

plt.close()

print("\nAll evaluation reports and plots saved!")

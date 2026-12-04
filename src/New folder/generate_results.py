import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, ConfusionMatrixDisplay

DATA_PATH = os.path.join("dataset", "landmarks_normalized.csv")
MODELS_DIR = "models"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

if not os.path.exists(DATA_PATH):
    print(f"ERROR: {DATA_PATH} not found.")
    exit()

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["label"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
X_test_scaled = scaler.transform(X_test)

model_files = {
    "Random Forest": "random_forest_model.pkl",
    "SVM": "svm_model.pkl",
    "MLP": "mlp_model.pkl",
}

accuracies = {}

for model_name, filename in model_files.items():
    model_path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(model_path):
        print(f"Skipping {model_name} - model file not found at {model_path}")
        continue

    model = joblib.load(model_path)
    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions)
    accuracies[model_name] = accuracy

    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, predictions, labels=labels)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

    fig, ax = plt.subplots(figsize=(10, 10))
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(f"{model_name} - Confusion Matrix (Test Accuracy: {accuracy*100:.2f}%)")
    plt.tight_layout()

    output_path = os.path.join(RESULTS_DIR, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {output_path}")

fig, ax = plt.subplots(figsize=(7, 5))
model_names = list(accuracies.keys())
accuracy_values = [accuracies[name] * 100 for name in model_names]

bars = ax.bar(model_names, accuracy_values, color=["#4C72B0", "#DD8452", "#55A868"])
ax.set_ylabel("Test Accuracy (%)")
ax.set_title("Model Comparison - Test Accuracy")
ax.set_ylim(0, 100)

for bar, value in zip(bars, accuracy_values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.2f}%",
            ha="center", fontsize=10, fontweight="bold")

plt.tight_layout()
comparison_path = os.path.join(RESULTS_DIR, "model_accuracy_comparison.png")
plt.savefig(comparison_path, dpi=150)
plt.close(fig)

print(f"Saved: {comparison_path}")
print("\nAll results saved to the results/ folder.")
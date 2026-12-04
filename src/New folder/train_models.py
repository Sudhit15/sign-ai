
import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

DATA_PATH = os.path.join("dataset", "landmarks_normalized.csv")
MODELS_DIR = "models"
RESULTS_DIR = "results"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

if not os.path.exists(DATA_PATH):
    print(f"ERROR: {DATA_PATH} not found. Run normalize_landmarks.py first.")
    exit()

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} samples across {df['label'].nunique()} letters.")

X = df.drop(columns=["label"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
    "SVM": SVC(kernel="rbf", random_state=42),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=1000,
        random_state=42
    ),
}

results = {}

for model_name, model in models.items():
    print(f"\nTraining {model_name}...")

    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions)
    results[model_name] = accuracy

    print(f"{model_name} Test Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, predictions, zero_division=0))

    # Generate confusion matrix for MLP only
    if model_name == "MLP":
        labels = sorted(y.unique())

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=labels
        )

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=labels
        )

        fig, ax = plt.subplots(figsize=(12, 10))
        disp.plot(
            ax=ax,
            cmap="Blues",
            xticks_rotation=90,
            values_format="d",
            colorbar=False
        )

        plt.title("MLP Confusion Matrix - SignAI")
        plt.tight_layout()

        cm_path = os.path.join(
            RESULTS_DIR, "mlp_confusion_matrix.png"
        )

        plt.savefig(cm_path, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close()

        print(f"Saved confusion matrix to {cm_path}")

    filename = model_name.lower().replace(" ", "_") + "_model.pkl"
    filepath = os.path.join(MODELS_DIR, filename)

    joblib.dump(model, filepath)
    print(f"Saved model to {filepath}")

scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
joblib.dump(scaler, scaler_path)

print(f"\nSaved scaler to {scaler_path}")

print("\n===== MODEL COMPARISON SUMMARY =====")

for model_name, accuracy in results.items():
    print(f"{model_name}: {accuracy * 100:.2f}%")

best_model_name = max(results, key=results.get)

print(
    f"\nBest performing model: {best_model_name} "
    f"({results[best_model_name] * 100:.2f}%)"
)

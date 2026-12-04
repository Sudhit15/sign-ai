import pandas as pd
import numpy as np
import os

RAW_CSV_PATH = os.path.join("dataset", "landmarks.csv")
NORMALIZED_CSV_PATH = os.path.join("dataset", "landmarks_normalized.csv")

if not os.path.exists(RAW_CSV_PATH):
    print(f"ERROR: {RAW_CSV_PATH} not found. Run collect_landmarks.py first.")
    exit()

df = pd.read_csv(RAW_CSV_PATH)
print(f"Loaded {len(df)} raw samples from {RAW_CSV_PATH}")


def normalize_landmarks(row):
    coords = []
    for i in range(21):
        coords.append([row[f"x{i}"], row[f"y{i}"], row[f"z{i}"]])
    coords = np.array(coords)

    wrist = coords[0]
    coords = coords - wrist

    middle_finger_tip = coords[12]
    hand_size = np.sqrt(np.sum(middle_finger_tip ** 2))

    if hand_size == 0:
        hand_size = 1e-6

    coords = coords / hand_size

    return coords.flatten().tolist()


print("Normalizing all samples... this may take a few seconds.")

normalized_rows = df.apply(normalize_landmarks, axis=1)

column_names = []
for i in range(21):
    column_names += [f"x{i}", f"y{i}", f"z{i}"]

normalized_df = pd.DataFrame(normalized_rows.tolist(), columns=column_names)
normalized_df.insert(0, "label", df["label"])

normalized_df.to_csv(NORMALIZED_CSV_PATH, index=False)

print(f"Done. Normalized dataset saved to {NORMALIZED_CSV_PATH}")
print(f"Total samples: {len(normalized_df)}")
print("\nSample counts per letter:")
print(normalized_df["label"].value_counts().sort_index())